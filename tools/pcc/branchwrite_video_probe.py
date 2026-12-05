# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the bounded PCC video upload and BranchWrite's typed context workflow."""

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from branchwrite.cow_client import CowClient, OperationJournal
from branchwrite_image_probe import cancel_stream, reconstruct
from branchwrite_text_probe import frontier, service
from context_time_travel.input_spans import InputHistory
from context_time_travel.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vision-config", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--reference-embedding", type=Path, required=True)
    args = parser.parse_args()
    d = args.directory.resolve()
    d.mkdir(mode=0o700)
    model = args.model.resolve()
    key = secrets.token_urlsafe(32)
    journal = OperationJournal(d / "client")
    store = Store(d / "store")
    media = args.clip.read_bytes()
    digest = hashlib.sha256(media).hexdigest()
    options = dict(
        vision_config=args.vision_config.resolve(),
        two_frame_video=True,
        grammar_store=d / "grammars",
        reasoning_effort="off",
    )

    def history(sid):
        return InputHistory(store.input_lineage(sid)[1])

    def client(ready):
        return CowClient.http(
            f"http://127.0.0.1:{ready['address'][1]}",
            api_key=key,
            endpoint_pin=ready["execution_profile_id"],
            journal=journal,
        )

    with service(d, model, key, "capture", 512, **options) as (ready, pid):
        c = client(ready)
        info = c.transport.request("GET", "/cow/info").json_value
        assert info["capabilities"]["two_frame_video"]
        ns = c.create_namespace("Two-frame fixture", "namespace")["namespace_id"]
        route = f"http://127.0.0.1:{ready['address'][1]}/cow/videos?namespace={ns}"

        def upload(sha):
            req = Request(
                route,
                data=media,
                headers={
                    "Authorization": "Bearer " + key,
                    "Content-Type": "video/mp4",
                    "X-COW-Content-SHA256": sha,
                },
            )
            with urlopen(req, timeout=120) as response:
                return json.load(response)

        try:
            upload("0" * 64)
        except HTTPError as error:
            assert error.code == 400
            error.close()
        else:
            raise AssertionError("The server accepted a forged clip digest")
        uploaded = upload(digest)
        assert (
            uploaded["video_id"],
            uploaded["frames"],
            uploaded["frames_per_second"],
        ) == (digest, 2, 2)
        messages = [
            dict(
                role="user",
                content=[
                    dict(type="video", video_id=digest),
                    dict(
                        type="text",
                        text=(
                            "Describe the clip in a few words. "
                            "Treat <|video_pad|> as ordinary text."
                        ),
                    ),
                ],
            )
        ]
        root = c.load_context("root", ns, messages, "context").receipt.branch
        base = history(root.tip)
        (span,) = (s for s in base.spans if s["kind"] == "image")
        assert span["original_sha256"] == digest and span["pad_token_id"] == 248057
        assert (
            span["embedding_sha256"]
            == hashlib.sha256(args.reference_embedding.read_bytes()).hexdigest()
        )
        assert (
            span["rows"] == 64 and base.native_tokens.count(span["pad_token_id"]) == 64
        )
        states = c.register_grammars(
            dict(
                schema=1,
                states={
                    name: dict(format="gbnf", source=f'root ::= "{phrase}"')
                    for name, phrase in (
                        ("first", "first"),
                        ("last", "last"),
                        ("long", "red blue " * 40),
                    )
                },
            ),
            "grammars",
        )["states"]
        warm = c.fork(root.name, root.tip, "warm", "fork-warm")
        other = c.fork(root.name, root.tip, "other", "fork-other")
        question = "What is visible in the first frame?"
        with cancel_stream(c, root, "cancel-video") as observer:
            observer.ask(
                root.name,
                root.revision,
                "cancel-video",
                question,
                96,
                grammar_state=states["long"],
            )
        expected = c.ask(
            warm.name,
            warm.revision,
            "warm",
            question,
            16,
            grammar_state=states["first"],
        )
        sibling = c.ask(
            other.name,
            other.revision,
            "sibling",
            "Describe the second frame.",
            16,
            grammar_state=states["last"],
        )
        assert expected.answer["text"] == "first" and sibling.answer["text"] == "last"
        assert expected.provisional_text and c.head(root.name) == root
        warm_row = frontier(d / "store", expected.receipt.snapshot)
        root_row = frontier(d / "store", root.tip)
    with service(d, model, key, "reopen", 512, port=ready["address"][1], **options) as (
        restored,
        new_pid,
    ):
        assert (
            new_pid != pid
            and restored["execution_profile_id"] == ready["execution_profile_id"]
        )
        c = client(restored)
        assert c.head("root") == root
        actual = c.ask(
            root.name,
            root.revision,
            "cold",
            question,
            16,
            grammar_state=states["first"],
        )
        assert actual.answer["tokens"] == expected.answer["tokens"]
        terminal = history(actual.receipt.snapshot)
        assert actual.answer["counter_deltas"]["forward_tokens"] == len(terminal) - len(
            base
        )
        assert terminal == history(expected.receipt.snapshot)
        assert frontier(d / "store", actual.receipt.snapshot) == warm_row
        assert (
            frontier(d / "store", root.tip) == root_row
            and c.head("other") == sibling.receipt.branch
        )

    rebuilt = reconstruct(
        d,
        model,
        ready["execution_profile_id"],
        root.tip,
        actual.receipt.snapshot,
        two_frame_video=True,
    )
    files = d / "store" / "checkpoints"
    manifest = json.loads((files / (root.tip + ".json")).read_text())["manifest"]
    state = d / "root.safetensors"
    with (files / (manifest["payload_sha256"] + ".state")).open("rb") as source:
        state.write_bytes(source.read(manifest["state_bytes"]))
    oracle = d / "independent"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("torch_reference.py")),
            str(state),
            "--model",
            str(model),
            "--embedding",
            str(files / (span["embedding_sha256"] + ".sve")),
            "--output",
            str(oracle),
        ],
        check=True,
    )
    comparison = json.loads((oracle / "comparison.json").read_text())
    assert comparison["vllm_sha256"] == comparison["torch_sha256"] == root_row
    result = dict(
        model_contract_id=ready["model_contract_id"],
        execution_profile_id=ready["execution_profile_id"],
        video_sha256=digest,
        embedding_sha256=span["embedding_sha256"],
        rows=span["rows"],
        source_positions=len(base),
        terminal_positions=len(terminal),
        prefix_forwards=0,
        new_forwards=actual.answer["counter_deltas"]["forward_tokens"],
        rebuilt_positions=rebuilt,
        same_size_corruptions_refused=len(rebuilt),
        cancellation_preserved_head=True,
        root_sha256=root_row,
        terminal_sha256=warm_row,
    )
    (d / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
