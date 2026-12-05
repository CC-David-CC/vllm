# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check an authenticated BranchWrite grammar fork across a fresh server."""

import argparse
import json
import secrets
import shutil
import struct
from contextlib import closing
from pathlib import Path

import regex
from branchwrite.cow_client import CowClient, CowClientError, OperationJournal
from branchwrite_text_probe import (
    check_torch_fixture,
    frontier,
    frontier_bytes,
    service,
)
from context_time_travel.store import IntegrityError, InvalidOperation, Store
from serve.cow_grammar_disk import DurableGrammarCatalog
from tools.qwen4_tokenizer import Qwen4Tokenizer

from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


def reconstruct(directory, model_path, snapshot, engine, saved, profile_id, mtp_depth):
    original = directory / "store"
    replay = directory / "rebuild"
    shutil.copytree(original, replay, ignore=shutil.ignore_patterns("checkpoints"))
    manifest = json.loads(
        (original / "checkpoints" / (snapshot + ".json")).read_text()
    )["manifest"]
    with closing(
        PCCBackend(model_path, 2071, trust_remote_code=True, mtp_depth=mtp_depth)
    ) as backend:
        assert backend.profile["execution_profile_id"] == profile_id
        model = PCCBranchingModel(replay, backend, backend.profile)
        before = backend.work_counters()["forward_tokens"]
        try:
            model.restore_checkpoint(snapshot)
        except IntegrityError:
            pass
        else:
            raise AssertionError("Missing numerical checkpoint reopened")
        try:
            model.rebuild_materialization(snapshot)
        except InvalidOperation:
            pass
        else:
            raise AssertionError("Constrained history rebuilt without its parser")
        assert backend.work_counters()["forward_tokens"] == before
        result = model.rebuild_materialization(snapshot, grammar_engine=engine)
        assert result["forward_tokens"] == len(model.history(snapshot))
        assert result["frontier_sha256"] == frontier(original, snapshot)
        assert model.controller(snapshot) == saved
        assert (
            model.prepare_checkpoint(snapshot).checkpoint.checksum
            == manifest["payload_sha256"]
        )
        return result["forward_tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference-fixtures", type=Path, nargs=2, required=True)
    parser.add_argument("--mtp-depth", type=int, choices=range(4), default=0)
    parser.add_argument("--explicit-greedy", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(mode=0o700)
    key = secrets.token_urlsafe(32)
    journal = OperationJournal(directory / "client")
    store_path = directory / "store"
    options = dict(grammar_store=directory / "grammars", mtp_depth=args.mtp_depth)
    with service(directory, args.model, key, "capture", 2071, **options) as (
        ready,
        pid,
    ):
        port = ready["address"][1]
        url = f"http://127.0.0.1:{port}"
        client_opts = dict(
            api_key=key, journal=journal, endpoint_pin=ready["execution_profile_id"]
        )
        client = CowClient.http(url, **client_opts)
        client.require_capabilities(
            ready["model_contract_id"],
            ready["execution_profile_id"],
            required=("text", "inline_grammars"),
        )
        torch_rows = dict(
            check_torch_fixture(client, store_path, fixture)
            for fixture in args.reference_fixtures
        )
        assert set(torch_rows) == {67, 2055}
        config = dict(
            schema=1,
            states={
                "choice": dict(
                    format="gbnf",
                    source='root ::= ("red" | "green") " number " [0-9] " confirmed"',
                ),
                "other": dict(format="gbnf", source='root ::= "done"'),
                "long": dict(
                    format="gbnf", source='root ::= "' + "red blue " * 40 + '"'
                ),
            },
        )
        registration = client.register_grammars(config, "register")
        state = registration["states"]["choice"]
        ns = client.create_namespace("Grammar resume", "namespace")["namespace_id"]
        root = client.prepare(
            "root", ns, "Choose a color and number.", "prepare"
        ).receipt.branch
        full_branch = client.fork(root.name, root.tip, "uninterrupted", "full-fork")
        cancel_branch = client.fork(root.name, root.tip, "cancelled", "cancel-fork")
        settings = (
            dict(temperature=0, min_p=0, top_k=0, top_p=1)
            if args.explicit_greedy
            else None
        )
        full = client.answer(
            full_branch.name,
            full_branch.revision,
            "full",
            32,
            grammar_state=state,
            settings=settings,
        )
        assert full.answer["grammar_complete"] and full.answer["stopped"]
        assert regex.fullmatch(
            r"(red|green) number [0-9] confirmed", full.answer["text"]
        )
        part = client.answer(
            root.name,
            root.revision,
            "partial",
            2,
            grammar_state=state,
            settings=settings,
        )
        assert len(part.answer["tokens"]) == 2 and not part.answer["grammar_complete"]
        head = part.receipt.branch
        try:
            client.continue_(
                head.name,
                head.revision,
                "wrong-state",
                32,
                grammar_state=registration["states"]["other"],
            )
        except CowClientError:
            assert client.head(head.name) == head
        else:
            raise AssertionError("Resume changed the grammar")
        cancelled = []

        def cancel_on_token(_):
            if not cancelled:
                cancelled.append(client.cancel_generation("cancel-grammar"))

        observer = CowClient.http(url, stream_handler=cancel_on_token, **client_opts)
        try:
            observer.answer(
                cancel_branch.name,
                cancel_branch.revision,
                "cancel-grammar",
                96,
                grammar_state=registration["states"]["long"],
            )
        except CowClientError:
            assert cancelled and not client.operation("cancel-grammar").durable
            assert client.head(cancel_branch.name) == cancel_branch
        else:
            raise AssertionError("Cancelled grammar continuation committed")
        branch = client.fork(head.name, head.tip, "warm", "warm-fork")
        warm = client.continue_(branch.name, branch.revision, "warm-finish", 32)
        assert warm.answer["counter_deltas"]["frontier_rows_exported"] == 1
        assert warm.answer["counter_deltas"]["forward_tokens"] == len(
            warm.answer["tokens"]
        )
        store = Store(store_path)
        saved = store.get_snapshot(head.tip)["controller"]
        expected = store.get_snapshot(warm.receipt.snapshot)["controller"]
        with DurableGrammarCatalog(
            directory / "grammars",
            Qwen4Tokenizer(args.model),
            saved["policy"]["eos_tokens"],
        ) as catalog:
            engine = catalog.resolve(controller=saved).engine
            session = engine.restore(saved, store.lineage(head.tip)[1])
            scores = struct.unpack("<248320f", frontier_bytes(store_path, head.tip))
            if args.explicit_greedy:
                from context_time_travel.min_p import choose

                def select(mask, temperature, min_p, draw):
                    return choose(
                        scores, mask, temperature=temperature, min_p=min_p, draw53=draw
                    )["token"]

                assert saved["schema"] == 3 and saved["next_draw"] == 0
                token = session._choose_min_p(select)
            else:
                token = session.choose(scores)
            assert token == warm.answer["tokens"][0]
        row = frontier(store_path, full.receipt.snapshot)
        assert frontier(store_path, warm.receipt.snapshot) == row
        assert part.answer["tokens"] + warm.answer["tokens"] == full.answer["tokens"]
    with service(directory, args.model, key, "reopen", 2071, port, **options) as (
        reopened,
        cold_pid,
    ):
        assert pid != cold_pid and ready == reopened
        client = CowClient.http(url, **client_opts)
        assert client.head(head.name) == head
        cold = client.continue_(head.name, head.revision, "cold-finish", 32)
        assert cold.answer["counter_deltas"]["forward_tokens"] == len(
            cold.answer["tokens"]
        )
        assert cold.answer["counter_deltas"]["frontier_rows_exported"] == 2
        assert cold.answer["grammar_complete"] and cold.answer["stopped"]
        assert cold.answer["tokens"] == warm.answer["tokens"]
        assert part.answer["text"] + cold.answer["text"] == full.answer["text"]
        assert frontier(store_path, cold.receipt.snapshot) == row
        assert store.get_snapshot(head.tip)["controller"] == saved
        assert store.get_snapshot(cold.receipt.snapshot)["controller"] == expected
        report = dict(
            server_pids=[pid, cold_pid],
            model_contract_id=ready["model_contract_id"],
            execution_profile_id=ready["execution_profile_id"],
            torch_rows=torch_rows,
            llguidance=registration["llguidance_version"],
            controller_schema=saved["schema"],
            full_row_sha256=row,
            tokens=full.answer["tokens"],
            text=full.answer["text"],
            warm=warm.answer["counter_deltas"],
            cold=cold.answer["counter_deltas"],
            partial_tokens=part.answer["tokens"],
            resumed_tokens=cold.answer["tokens"],
        )
    report["reconstruction_forwards"] = reconstruct(
        directory,
        args.model,
        head.tip,
        engine,
        saved,
        ready["execution_profile_id"],
        args.mtp_depth,
    )
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
