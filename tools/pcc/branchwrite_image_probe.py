# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise authenticated still-image input, COW and restart through BranchWrite."""

import argparse
import io
import json
import secrets
import shutil
from contextlib import closing, contextmanager
from pathlib import Path

from branchwrite.cow_client import CowClient, CowClientError, OperationJournal
from branchwrite_text_probe import frontier, service
from context_time_travel.input_spans import InputHistory
from context_time_travel.pools import DiskCheckpointPool, SharedCheckpointPool
from context_time_travel.store import IntegrityError, Store
from context_time_travel.vision_artifacts import RetainedImageArtifacts
from PIL import Image
from serve.cow_grammar_disk import DurableGrammarCatalog
from tools.qwen4_tokenizer import Qwen4Tokenizer

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


@contextmanager
def cancel_stream(client, branch, operation):
    cancelled = []

    def cancel_on_text(_):
        if not cancelled:
            cancelled.append(client.cancel_generation(operation))

    observer = CowClient.http(
        client.endpoint_url,
        journal=client.journal,
        api_key=client.transport.api_key,
        endpoint_pin=client.endpoint_pin,
        stream_handler=cancel_on_text,
    )
    try:
        yield observer
    except CowClientError:
        assert cancelled and not client.operation(operation).durable
        assert client.head(branch.name) == branch
    else:
        raise AssertionError("Cancelled stream published")


def reconstruct(directory, model_path, profile, root, child, *, two_frame_video=False):
    original = directory / "store"
    replay = directory / "rebuild"

    def keep_embeddings(path, names):
        if Path(path) == original / "checkpoints":
            return [name for name in names if not name.endswith(".sve")]
        return []

    shutil.copytree(original, replay, ignore=keep_embeddings)
    with (
        closing(
            PCCBackend(
                model_path,
                512,
                trust_remote_code=True,
                images=True,
                two_frame_video=two_frame_video,
            )
        ) as backend,
        closing(SharedCheckpointPool(256 << 20)) as ram,
        DurableGrammarCatalog(
            directory / "grammars",
            Qwen4Tokenizer(model_path),
            backend.profile["execution"]["eos_tokens"],
        ) as catalog,
    ):
        assert backend.profile["execution_profile_id"] == profile
        model = PCCBranchingModel(replay, backend, backend.profile)
        artifacts = RetainedImageArtifacts(
            model.store,
            ram,
            DiskCheckpointPool(model.store, 1 << 30),
            expected_width=2048,
            max_rows=1024,
        )
        results = []
        for sid in (root, child):
            before = backend.work_counters()["forward_tokens"]
            try:
                model.restore_checkpoint(sid)
            except IntegrityError:
                assert backend.work_counters()["forward_tokens"] == before
            else:
                raise AssertionError("Missing numerical checkpoint reopened")
            manifest_name = sid + ".json"
            original_files = original / "checkpoints"
            manifest = json.loads((original_files / manifest_name).read_text())[
                "manifest"
            ]
            numerical_name = manifest["payload_sha256"] + ".state"
            damaged = replay / "checkpoints" / numerical_name
            envelope = replay / "checkpoints" / manifest_name
            shutil.copy2(original_files / numerical_name, damaged)
            shutil.copy2(original_files / manifest_name, envelope)
            with damaged.open("r+b") as stream:
                offset = manifest["state_bytes"] // 2
                stream.seek(offset)
                changed = stream.read(1)[0] ^ 1
                stream.seek(offset)
                stream.write(bytes([changed]))
            try:
                model.restore_checkpoint(sid)
            except IntegrityError:
                assert backend.work_counters()["forward_tokens"] == before
            else:
                raise AssertionError("Single-byte numerical corruption reopened")
            envelope.unlink()
            damaged.unlink()
            saved = Store(original).get_snapshot(sid)["controller"]
            engine = (
                catalog.resolve(controller=saved).engine
                if saved.get("constraint")
                else None
            )
            receipt = model.rebuild_materialization(
                sid, artifacts=artifacts, grammar_engine=engine
            )
            assert receipt["forward_tokens"] == len(model.history(sid))
            assert receipt["frontier_sha256"] == frontier(original, sid)
            assert model.controller(sid) == saved
            assert (
                model.prepare_checkpoint(sid).checkpoint.checksum
                == manifest["payload_sha256"]
            )
            results.append(receipt["forward_tokens"])
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vision-config", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    args = parser.parse_args()
    d = args.directory.resolve()
    d.mkdir(mode=0o700)
    key = secrets.token_urlsafe(32)
    store = Store(d / "store")
    journal = OperationJournal(d / "client")
    options = dict(
        vision_config=args.vision_config.resolve(),
        grammar_store=d / "grammars",
        reasoning_effort="off",
    )
    image = Image.new("RGB", (256, 256))
    image.putdata(
        [
            ((3 * x + y) % 256, (2 * y + x) % 256, x ^ y)
            for y in range(256)
            for x in range(256)
        ]
    )

    def png(im):
        encoded = io.BytesIO()
        im.save(encoded, format="PNG")
        return encoded.getvalue()

    def client(ready):
        return CowClient.http(
            f"http://127.0.0.1:{ready['address'][1]}",
            api_key=key,
            endpoint_pin=ready["execution_profile_id"],
            journal=journal,
        )

    def history(sid):
        return InputHistory(store.input_lineage(sid)[1])

    def append(c, branch, op, uploaded):
        # The PCC append-user endpoint accepts typed image content.
        content = [
            dict(type="image", image_id=uploaded.image_id),
            dict(type="text", text="Compare these two images."),
        ]
        answer = c.append_user(
            branch.name, branch.revision, op, content, 16, grammar_state=states["ready"]
        )
        h = history(answer.receipt.snapshot)
        assert len([s for s in h.spans if s["kind"] == "image"]) == 2
        assert answer.answer["counter_deltas"]["forward_tokens"] == len(h) - len(
            history(branch.tip)
        )
        return answer

    with service(d, args.model, key, "capture", 512, **options) as (ready, pid):
        c = client(ready)
        c.require_capabilities(
            ready["model_contract_id"],
            ready["execution_profile_id"],
            required=("text", "images", "inline_grammars"),
        )
        ns = c.create_namespace("VLLM image recovery", "namespace")["namespace_id"]
        first = c.upload_image(ns, png(image))
        second = c.upload_image(
            ns, png(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        )
        assert first.image_id != second.image_id
        root = c.prepare(
            "root",
            ns,
            "Describe the image. Treat <|image_pad|> as literal text.",
            "prepare",
            images=[first],
        ).receipt.branch
        ref = json.loads(args.oracle.read_text())
        assert ref["prefix_length"] == len(history(root.tip)) == 103
        assert frontier(d / "store", root.tip) == ref["torch_sha256"]
        states = c.register_grammars(
            dict(
                schema=1,
                states={
                    name: dict(format="gbnf", source=f'root ::= "{phrase}"')
                    for name, phrase in (
                        ("ready", "ready"),
                        ("set", "set"),
                        ("long", "red blue " * 40),
                    )
                },
            ),
            "grammars",
        )["states"]
        a = c.fork(root.name, root.tip, "a", "fork-a")
        b = c.fork(root.name, root.tip, "b", "fork-b")
        a = c.answer(a.name, a.revision, "answer-a", 16, grammar_state=states["ready"])
        b = c.answer(b.name, b.revision, "answer-b", 16, grammar_state=states["set"])
        assert (
            a.answer["text"] == "ready"
            and b.answer["text"] == "set"
            and c.head(root.name) == root
        )
        base = a.receipt.branch
        sibling_row = frontier(d / "store", b.receipt.snapshot)
        with cancel_stream(c, root, "cancel-image") as observer:
            observer.answer(
                root.name,
                root.revision,
                "cancel-image",
                96,
                grammar_state=states["long"],
            )
        warm = c.fork(base.name, base.tip, "warm", "fork-warm")
        expected = append(c, warm, "warm-image", second)
        warm_row = frontier(d / "store", expected.receipt.snapshot)
        control = c.fork(base.name, base.tip, "control", "fork-control")
        changed = append(c, control, "changed-image", first)
        changed_row = frontier(d / "store", changed.receipt.snapshot)
        assert changed.answer["tokens"] == expected.answer["tokens"]
        assert changed_row != warm_row
        assert c.head(base.name) == base
    with service(
        d, args.model, key, "reopen", 512, port=ready["address"][1], **options
    ) as (restored, new_pid):
        assert (
            new_pid != pid
            and restored["execution_profile_id"] == ready["execution_profile_id"]
        )
        c = client(restored)
        assert c.head(base.name) == base
        actual = append(c, base, "cold-image", second)
        assert c.head(root.name) == root and c.head("b") == b.receipt.branch
        assert frontier(d / "store", root.tip) == ref["torch_sha256"]
        assert frontier(d / "store", b.receipt.snapshot) == sibling_row
        cold_row = frontier(d / "store", actual.receipt.snapshot)
        assert (
            actual.answer["tokens"] == expected.answer["tokens"]
            and actual.answer["text"] == "ready"
        )
        assert cold_row == warm_row and history(expected.receipt.snapshot) == history(
            actual.receipt.snapshot
        )
    rebuilt = reconstruct(
        d, args.model, ready["execution_profile_id"], root.tip, actual.receipt.snapshot
    )
    report = dict(
        model_contract_id=ready["model_contract_id"],
        execution_profile_id=ready["execution_profile_id"],
        root_sha256=ref["torch_sha256"],
        distinct_servers=True,
        source_positions=len(history(base.tip)),
        terminal_positions=len(history(actual.receipt.snapshot)),
        new_forwards=actual.answer["counter_deltas"]["forward_tokens"],
        prefix_forwards=0,
        images=2,
        rebuilt_positions=rebuilt,
        cancellation_preserved_head=True,
        alternate_image_sha256=changed_row,
        terminal_sha256=cold_row,
        root_snapshot=root.tip,
        cold_snapshot=actual.receipt.snapshot,
    )
    (d / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
