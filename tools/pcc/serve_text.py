# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve a single vLLM worker through PCC's authenticated text API."""

import argparse
import json
import os
import signal
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from context_time_travel.coordinator import ContextCoordinator
from context_time_travel.pools import PoolConfig
from serve.cow_adapter import CowAdapter
from serve.cow_http import (
    make_server,
    model_text_components,
    vision_preparer_from_config,
)
from serve.cow_text_adapter import CowTextAdapter
from serve.cow_workspace import CowWorkspace

from vllm.entrypoints.common.startup import cli_env_setup
from vllm.entrypoints.pcc.backend import PCCBackend
from vllm.entrypoints.pcc.model import PCCBranchingModel


def server_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--prefill-chunk", type=int)
    parser.add_argument("--resident-cache-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--grammar-store", type=Path)
    parser.add_argument(
        "--vision-config", type=Path, help="PCC retained-image encoder configuration"
    )
    parser.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"))
    parser.add_argument("--two-frame-video", action="store_true")
    parser.add_argument("--mtp-depth", type=int, choices=range(4), default=0)
    parser.add_argument("--reference-grouped-qsa", action="store_true")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "nvfp4"))
    parser.add_argument("--reference-gdn-sum", action="store_true")
    parser.add_argument("--indexer-kv-dtype", choices=("auto", "fp8"))
    parser.add_argument("--approved-adapter-version", type=Path)
    parser.add_argument("--approved-adapter-sha256")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


@contextmanager
def open_server(args, key):
    profile = {}

    def load(gpu):
        if gpu != 0:
            raise ValueError("The vLLM text worker requires logical device zero")
        backend = PCCBackend(
            args.model,
            args.capacity,
            trust_remote_code=args.trust_remote_code,
            images=args.vision_config is not None,
            two_frame_video=args.two_frame_video,
            mtp_depth=args.mtp_depth,
            kv_cache_dtype=args.kv_cache_dtype,
            indexer_kv_dtype=args.indexer_kv_dtype,
            reference_gdn_sum=args.reference_gdn_sum,
            prefill_chunk=args.prefill_chunk,
            reference_grouped_qsa=args.reference_grouped_qsa,
            resident_cache_bytes=args.resident_cache_bytes,
            adapter_version=args.approved_adapter_version,
            adapter_version_sha256=args.approved_adapter_sha256,
        )
        try:
            model = PCCBranchingModel(args.store, backend, backend.profile)
            profile.update(backend.profile)
            return model
        except BaseException:
            backend.close()
            raise

    with ExitStack() as stack:
        first = load(0)
        stack.callback(first.backend.close)
        initial = [first]

        def factory(gpu):
            return initial.pop() if initial and gpu == 0 else load(gpu)

        identity = {
            k: profile[k] for k in ("model_contract_id", "execution_profile_id")
        }
        template = (
            {"reasoning_effort": args.reasoning_effort}
            if args.reasoning_effort
            else None
        )
        components = model_text_components(
            args.model,
            template,
            model_contract_id=identity["model_contract_id"],
            mixed_inputs=args.vision_config is not None,
            video=args.two_frame_video,
        )
        preparer = None
        if args.vision_config is not None:
            preparer = vision_preparer_from_config(
                first.store, components["mixed_renderer"], profile, args.vision_config
            )
        coordinator = ContextCoordinator(
            args.store, PoolConfig(), factory, input_preparer=preparer
        )
        stack.callback(coordinator.close)
        coordinator.ready()
        adapter = CowAdapter(coordinator)
        text = CowTextAdapter(adapter, **components, vision_preparer=preparer)
        workspace = CowWorkspace(
            coordinator.store,
            text.tokenizer,
            root_mode_resolver=text.root_mode_for_projection,
        )
        catalog = None
        if args.grammar_store is not None:
            from serve.cow_grammar_disk import DurableGrammarCatalog

            catalog = stack.enter_context(
                DurableGrammarCatalog(
                    args.grammar_store,
                    text.tokenizer,
                    profile["execution"]["eos_tokens"],
                )
            )
        server = make_server(
            adapter,
            port=args.port,
            api_key=key,
            text_adapter=text,
            workspace=workspace,
            grammar_catalog=catalog,
            connection_info={
                **identity,
                "eos_tokens": profile["execution"]["eos_tokens"],
            },
        )
        server.daemon_threads = False
        stack.callback(server.server_close)
        yield server, identity, first


def main():
    cli_env_setup()
    parser = server_parser()
    args = parser.parse_args()
    key = os.environ.get("PCC_API_KEY")
    if not key:
        parser.error("Set PCC_API_KEY for authenticated text access")
    if args.grammar_store is not None:
        from importlib.metadata import version

        from context_time_travel.grammar_first import LLGUIDANCE_VERSION

        if version("llguidance") != LLGUIDANCE_VERSION:
            parser.error(f"--grammar-store requires llguidance=={LLGUIDANCE_VERSION}")
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    with open_server(args, key) as (server, identity, _):
        print(
            json.dumps(dict(event="ready", address=server.server_address, **identity)),
            flush=True,
        )
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
