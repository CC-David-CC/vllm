# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM numerical backend for PCC's canonical BranchingModel."""

import hashlib
import json
import queue
import shutil
import struct
import tempfile
import threading
import weakref
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import vllm
from vllm import LLM, envs
from vllm.platforms import current_platform

from .checkpoint import CHECKPOINT_VERSION, VOCAB_SIZE, canonical_json, sha256_file
from .worker import PCCWorker

if TYPE_CHECKING:
    from context_time_travel.input_spans import InputHistory


def _identity(fields):
    return hashlib.sha256(canonical_json(fields).encode()).hexdigest()


@dataclass(frozen=True)
class _ResidentImage:
    identity: bytes
    handle: str
    history: "tuple | InputHistory"
    frontier: tuple
    page_bytes: int

    def __len__(self):
        return self.page_bytes + len(self.frontier) * 4 + len(self.history) * 4


@dataclass(eq=False)
class _PendingImage:
    result: dict
    history: "tuple | InputHistory"


@dataclass(eq=False)
class _Lease:
    image: _ResidentImage | None = None
    # A selected-token step keeps its logits on the worker until publication.
    pending: _PendingImage | None = None


class PCCBackend:
    """Own one private vLLM engine. PCC owns history, access and publication."""

    vocab_size = VOCAB_SIZE
    preceding_receipts: tuple[dict, ...] = ()
    resident_image_type = _ResidentImage  # unref: ignore[unused-attribute]

    def __init__(
        self,
        model: Path,
        capacity: int,
        *,
        trust_remote_code: bool = False,
        execution_profile: str = "reference",
        images: bool = False,
        two_frame_video: bool = False,
        mtp_depth: int = 0,
        kv_cache_dtype: Literal["auto", "nvfp4"] | None = None,
        indexer_kv_dtype: Literal["auto", "fp8"] | None = None,
        prefill_chunk: int | None = None,
        reference_gdn_sum: bool = False,
        reference_grouped_qsa: bool = False,
        resident_cache_bytes: int = 4 * 1024**3,
        adapter_version: Path | None = None,
        adapter_version_sha256: str | None = None,
    ):
        from context_time_travel.execution_receipt import (
            DIRECT_RESUME_CONTRACT,
            MTP_VERIFIED_DECODE,
        )

        if type(capacity) is not int or capacity <= 0:
            raise ValueError("PCC capacity must be positive")
        if prefill_chunk is None:
            prefill_chunk = capacity
        if type(prefill_chunk) is not int or not 0 < prefill_chunk <= capacity:
            raise ValueError("PCC prefill chunk must fit the model context")
        if type(resident_cache_bytes) is not int or resident_cache_bytes <= 0:
            raise ValueError("PCC resident cache budget must be positive")
        self._resident_cache_bytes = resident_cache_bytes
        if execution_profile not in ("reference", "experimental-blackwell-fp8"):
            raise ValueError(f"Unknown PCC execution profile {execution_profile!r}")
        reference = execution_profile == "reference"
        if reference_gdn_sum and not reference:
            raise ValueError("Torch GDN reduction requires the reference profile")
        if reference_grouped_qsa and not reference:
            raise ValueError(
                "Grouped reference attention requires reference arithmetic"
            )
        if (
            type(mtp_depth) is not int
            or mtp_depth not in range(4)
            or (mtp_depth and (images or not reference))
        ):
            raise ValueError("PCC MTP requires reference text at depth 1, 2 or 3")
        self._mixed = images
        if two_frame_video and not images:
            raise ValueError("Two-frame video requires retained media")
        if images and not reference:
            raise ValueError("Retained images require the reference execution profile")
        model = Path(model).resolve(strict=True)
        config = json.loads((model / "config.json").read_text())
        self._video_token_id = config["video_token_id"] if two_frame_video else None
        fp8 = "quantization_config" in config
        if kv_cache_dtype is None:
            kv_cache_dtype = "auto" if reference else "nvfp4"
        if indexer_kv_dtype is None:
            indexer_kv_dtype = "fp8" if fp8 else "auto"
        if not reference and not (
            config.get("quantization_config", {}).get("quant_method") == "fp8"
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
            and envs.VLLM_USE_DEEP_GEMM_E8M0
            and kv_cache_dtype == "nvfp4"
            and indexer_kv_dtype == "fp8"
        ):
            raise ValueError(
                "The Blackwell FP8 profile requires FP8 weights, SM120 and "
                "VLLM_USE_DEEP_GEMM_E8M0=1 with NVFP4 KV and an FP8 indexer"
            )
        self._text = config["text_config"]
        self._capacity = capacity
        index = json.loads((model / "model.safetensors.index.json").read_text())
        weights = {
            name: sha256_file(model / name)
            for name in sorted(set(index["weight_map"].values()))
        }
        weight_id = _identity(weights)
        if (adapter_version is None) != (adapter_version_sha256 is None):
            raise ValueError(
                "An adapter version requires its approved manifest SHA-256"
            )
        if adapter_version is not None and (
            fp8 or not reference or mtp_depth or images
        ):
            raise ValueError(
                "PCC adapter serving requires reference BF16 text with MTP off"
            )
        engine_options: dict[str, Any] = (
            {"enable_mm_embeds": True, "limit_mm_per_prompt": {"image": 0, "video": 0}}
            if images
            else {}
        )
        if mtp_depth:
            engine_options.update(
                speculative_config={
                    "method": "mtp",
                    "num_speculative_tokens": mtp_depth,
                },
                async_scheduling=False,
            )
        adapter_source = None
        if adapter_version is not None and adapter_version_sha256 is not None:
            from tools.qwen4_pytorch_lora import read_candidate

            candidate, checkpoint, source = read_candidate(
                adapter_version, adapter_version_sha256, weights_only=True
            )
            if candidate["base_sha256"] != weight_id:
                raise ValueError("Approved adapter belongs to different base weights")
            adapter_source = source, checkpoint["files"]
            engine_options.update(
                enable_lora=True,
                max_loras=1,
                max_lora_rank=8,
                lora_dtype="bfloat16",
                lora_split_k_reduction="kernel",
                lora_target_modules=["lm_head"],
            )
        self._engine = LLM(
            model=str(model),
            trust_remote_code=trust_remote_code,
            language_model_only=not images,
            **engine_options,
            max_model_len=capacity,
            max_num_seqs=1,
            max_num_batched_tokens=prefill_chunk,
            enable_prefix_caching=False,
            enable_extensible_kv_cache=False,
            gpu_memory_utilization=0.88,
            enforce_eager=reference,
            enable_flashinfer_autotune=False,
            moe_backend="triton" if reference else "auto",
            gdn_prefill_backend="triton" if reference else None,
            sparse_indexer_topk_backend="torch",
            kv_cache_dtype=kv_cache_dtype,
            attention_config={"indexer_kv_dtype": indexer_kv_dtype},
            engram_config={"disk_offload": not fp8, "cpu_offload": False},
            additional_config={
                "qwen4_reference_arithmetic": reference,
                **({"qwen4_reference_gdn_sum": True} if reference_gdn_sum else {}),
                **(
                    {"qwen4_reference_grouped_qsa": True}
                    if reference_grouped_qsa
                    else {}
                ),
            },
            worker_extension_cls=f"{PCCWorker.__module__}.{PCCWorker.__qualname__}",
        )
        self._lock = threading.RLock()
        self._drops: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._handles: weakref.WeakValueDictionary[str, _ResidentImage] = (
            weakref.WeakValueDictionary()
        )
        self._leases: dict[_Lease, int] = {}
        self._closed = False
        self._adapter_dir = None
        try:
            lora_request = None
            if adapter_source is not None:
                from vllm.lora.request import LoRARequest

                source, files = adapter_source
                self._adapter_dir = tempfile.TemporaryDirectory(prefix="pcc-head-lora-")
                directory = Path(self._adapter_dir.name)
                for name in ("adapter_model.safetensors", "adapter_config.json"):
                    shutil.copyfile(source / name, directory / name)
                    if sha256_file(directory / name) != files[name]:
                        raise ValueError("Adapter changed while staging its weights")
                identity = _identity(
                    {
                        n: files[n]
                        for n in ("adapter_model.safetensors", "adapter_config.json")
                    }
                )
                lora_request = LoRARequest(identity, 1, str(directory))
                if not self._engine.llm_engine.add_lora(
                    lora_request
                ) or not self._engine.llm_engine.pin_lora(1):
                    raise ValueError("vLLM could not load and pin the approved adapter")
            self.native_pid, worker = self._rpc(
                PCCWorker.pcc_open,
                execution_profile,
                two_frame_video,
                (
                    lora_request.lora_name,
                    lora_request.lora_int_id,
                    lora_request.lora_path,
                )
                if lora_request is not None
                else None,
            )
            if worker.get("mtp_depth", 0) != mtp_depth:
                raise ValueError("Worker MTP depth differs from its PCC profile")
            from tiktoken import Encoding

            encoding = getattr(self._engine.get_tokenizer(), "model", None)
            if not isinstance(encoding, Encoding):
                raise ValueError("PCC requires the official Qwen4 tiktoken vocabulary")
            self._decode_token = encoding.decode_single_token_bytes
            generation = json.loads((model / "generation_config.json").read_text())
            self._eos = generation.get("eos_token_id", self._text["eos_token_id"])
            if isinstance(self._eos, int):
                self._eos = [self._eos]
            model_identity = {"weights": weight_id, "files": worker["model_manifest"]}
            self._adapter_sha256 = worker.get("adapter_sha256")
            requested = lora_request.lora_name if lora_request is not None else None
            if self._adapter_sha256 != requested:
                raise ValueError(
                    "PCC worker and owner disagree on the attached adapter"
                )
            if lora_request is not None:
                model_identity["adapter"] = lora_request.lora_name
            model_id = _identity(model_identity)
            runtime = Path(vllm.__file__).parent
            closure = {
                str(file.relative_to(runtime)): sha256_file(file)
                for file in sorted(runtime.rglob("*"))
                if file.is_file() and file.suffix in (".py", ".so")
            }
            exec_config = {
                "GPU": [0],
                "capacity": capacity,
                "prefill_chunk": prefill_chunk,
                "resume_contract": DIRECT_RESUME_CONTRACT,
                "prefill_operator": "layer-prefill",
                "generated_operator": "direct-decode",
                "native_request_protocol": "consumed-greedy-ack-v1",
                "speculative_depth": mtp_depth,
                "eos_tokens": self._eos,
            }
            if mtp_depth:
                exec_config["speculative_operator"] = MTP_VERIFIED_DECODE
            if not reference:
                exec_config["numerical_profile"] = execution_profile
            else:
                exec_config.update(
                    state_format=f"vllm-pcc-safetensors-v{CHECKPOINT_VERSION}",
                    selected_token_protocol="consumed-selected-receipt-v1",
                    grammar_selection_protocol="finite-mask-argmax-v1",
                    sampling_protocol="finite-mask-argmax-v1",
                )
            if images:
                from context_time_travel.vision_execution import (
                    RESUME_CONTRACT,
                    VISION_PROTOCOL,
                )

                exec_config.update(
                    resume_contract=RESUME_CONTRACT,
                    vision_protocol=VISION_PROTOCOL,
                    embedding_width=self._text["hidden_size"],
                    state_format=f"vllm-pcc-image-safetensors-v{CHECKPOINT_VERSION}",
                )
            if two_frame_video:
                from serve.cow_vision import VIDEO_PROTOCOL

                exec_config["video_protocol"] = VIDEO_PROTOCOL
            execution_id = _identity(
                {
                    "model": model_id,
                    "runtime": _identity(closure),
                    "worker": worker,
                    "execution": exec_config,
                }
            )
            self.profile = {
                "backend": "vllm",
                "model_path": str(model),
                "model_weights_sha256": weight_id,
                "model_contract_id": model_id,
                "execution_profile_id": execution_id,
                "execution": exec_config,
            }
            self._tokenizer_id = _identity(worker["model_manifest"])
            self._grammar_tokenizer_hash = None
        except BaseException:
            self.close()
            raise

    def _rpc(self, method, *args):
        (result,) = self._engine.collective_rpc(method.__name__, args=args)
        return result

    def _drain(self):
        pending = []
        while True:
            try:
                pending.append(self._drops.get_nowait())
            except queue.Empty:
                break
        if pending:
            try:
                self._rpc(PCCWorker.pcc_drop, pending)
            except BaseException:
                for handle in pending:
                    self._drops.put(handle)
                raise

    def _image(self, result, history):
        handle = result["handle"]
        try:
            raw = result["frontier"]
            if len(raw) != self.vocab_size * 4 or result["count"] != len(history):
                raise ValueError("Incomplete vLLM consumed frontier")
            image = _ResidentImage(
                bytes.fromhex(handle),
                handle,
                history,
                struct.unpack(f"<{self.vocab_size}f", raw),
                result["page_bytes"],
            )
            self._handles[handle] = image
            weakref.finalize(image, self._drops.put, handle)
        except BaseException:
            self._drops.put(handle)
            raise
        return image

    def new_cache(self):  # unref: ignore[unused-method]
        from context_time_travel.checkpoint_cache import CheckpointCache

        return CheckpointCache(self._resident_cache_bytes, 128)

    def metadata(self, key):
        if key == "general.architecture":
            return self._text["model_type"]
        if key == self._text["model_type"] + ".rope.freq_base":
            return self._text.get("rope_parameters", {}).get(
                "rope_theta", self._text.get("rope_theta")
            )
        raise KeyError(key)

    def contract_fields(self):  # unref: ignore[unused-method]
        fields = {"tokenizer_identity": self._tokenizer_id}
        if self._adapter_sha256 is not None:
            fields["adapters"] = (self._adapter_sha256,)
        return fields

    def capabilities(self):
        from context_time_travel.capabilities import NativeCapabilities

        return NativeCapabilities(
            backend="vllm",
            family="moe",
            model_contract_id=self.profile["model_contract_id"],
            execution_profile_id=self.profile["execution_profile_id"],
            inputs=("text", "image") if self._mixed else ("text",),
            state_format=self.profile["execution"].get(
                "state_format", f"vllm-pcc-safetensors-v{CHECKPOINT_VERSION}"
            ),
            resume_contract=self.profile["execution"]["resume_contract"],
            max_context=self._capacity,
            sampling_protocol=self.profile["execution"].get("sampling_protocol"),
            selected_token_protocol=self.profile["execution"].get(
                "selected_token_protocol"
            ),
            grammar_selection_protocol=self.profile["execution"].get(
                "grammar_selection_protocol"
            ),
            native_residency=True,
            physical_prefix_sharing=True,
            speculative_depth=self.profile["execution"]["speculative_depth"],
        )

    def piece(self, token):
        return self._decode_token(token)

    def validate_grammar_engine(self, engine):
        from context_time_travel.grammar_first import GrammarEngine
        from context_time_travel.store import IntegrityError
        from tools.qwen4_tokenizer import Qwen4Tokenizer

        if not isinstance(engine, GrammarEngine):
            raise ValueError("Expected a PCC grammar engine")
        if self._grammar_tokenizer_hash is None:
            tokenizer = Qwen4Tokenizer(self.profile["model_path"])
            if any(
                tokenizer.token_bytes(i) != self.piece(i)
                for i in range(self.vocab_size)
            ):
                raise IntegrityError("PCC and vLLM token vocabularies differ")
            self._grammar_tokenizer_hash = GrammarEngine._tokenizer_hash(tokenizer)
        if engine.tokenizer_sha256 != self._grammar_tokenizer_hash:
            raise IntegrityError("Grammar tokenizer differs from the vLLM checkpoint")

    def is_eog(self, token):
        return token in self._eos

    @contextmanager
    def lease(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed vLLM backend")
            self._drain()
            lease = _Lease()
            self._leases[lease] = threading.get_ident()
            try:
                yield lease
            finally:
                if lease.pending is not None:
                    self._drops.put(lease.pending.result["handle"])
                del self._leases[lease]
                lease.image = None
                self._drain()

    def _require_lease(self, lease):
        if self._closed or self._leases.get(lease) != threading.get_ident():
            raise ValueError(
                "vLLM lease is foreign, inactive or owned by another thread"
            )

    def position(self, lease):
        self._require_lease(lease)
        if lease.pending is not None:
            return len(lease.pending.history) - 1
        return -1 if lease.image is None else len(lease.image.history) - 1

    def consume(self, lease, ids):
        self._consume(lease, ids, selected=False)

    def consume_inputs(self, lease, spans, *, embeddings):
        from context_time_travel.input_spans import InputHistory

        self._require_lease(lease)
        if not self._mixed:
            raise ValueError("Retained inputs require the image execution profile")
        delta = InputHistory(spans)
        tail = ()
        if lease.image is not None and any(s["kind"] == "image" for s in delta.spans):
            # The immutable history can coalesce user and generated text in one
            # span. End incremental prefill at the closing image delimiter so
            # replay can recover the original operators from the spans alone.
            trailing = delta.spans[-1]
            if trailing["kind"] != "text":
                raise ValueError("An image extension must end in text")
            tail = tuple(trailing["tokens"][1:])
            if tail:
                delta = delta.segment(0, len(delta) - len(tail))
        self._consume(
            lease,
            delta.native_tokens,
            selected=False,
            delta=delta,
            embeddings=embeddings,
        )
        if tail:
            prefill = self.last_execution_receipt
            self.consume(lease, tail)
            self.preceding_receipts = (prefill,)

    def consume_generated(self, lease, ids):  # unref: ignore[unused-method]
        self._require_lease(lease)
        if len(ids) != 1 or lease.image is None:
            raise ValueError("Selected decode requires one token and a consumed source")
        self._consume(lease, ids, selected=True)

    def choose_legal(self, lease, mask):  # unref: ignore[unused-method]
        self._require_lease(lease)
        handle = (
            lease.pending.result["handle"]
            if lease.pending
            else self.export(lease).handle
        )
        return self._rpc(PCCWorker.pcc_choose_legal, handle, mask)

    def sample_legal(  # unref: ignore[unused-method]
        self, lease, mask, temperature, min_p, draw53, *, top_k=0, top_p=1.0
    ):
        if self.profile["execution"].get(
            "sampling_protocol"
        ) != "finite-mask-argmax-v1" or (temperature, min_p, draw53, top_k, top_p) != (
            0,
            0,
            0,
            0,
            1,
        ):
            raise ValueError(
                "The vLLM reference sampler requires unfiltered greedy settings"
            )
        return self.choose_legal(lease, mask)

    def _consume(self, lease, ids, *, selected, delta=None, embeddings=None):
        self._require_lease(lease)
        ids = tuple(ids)
        prior = lease.pending
        if prior is not None:
            handle, history = prior.result["handle"], prior.history
        elif lease.image is not None:
            handle, history = lease.image.handle, lease.image.history
        else:
            handle, history = None, ()
            if self._mixed:
                from context_time_travel.input_spans import InputHistory

                history = InputHistory([])
        if not ids or len(history) + len(ids) > self._capacity:
            raise ValueError("Invalid consumed extension")
        target = history + (delta if delta is not None else ids)
        additions, payloads = [], {}
        if delta is not None:
            from context_time_travel.vision_execution import validate_boundary

            validate_boundary(
                target,
                capacity=self._capacity,
                vocab=self.vocab_size,
                width=self._text["hidden_size"],
            )
            additions = self._images(delta, len(history))
            for span in delta.spans:
                if span["kind"] == "image":
                    key = span["embedding_sha256"]
                    value = embeddings[key]
                    if value.sha256 != key or value.nbytes != span["embedding_bytes"]:
                        raise ValueError(
                            "Retained image differs from its canonical span"
                        )
                    payloads[key] = value.payload
        result = self._rpc(
            PCCWorker.pcc_consume, handle, list(ids), selected, additions, payloads
        )
        if selected:
            lease.pending = _PendingImage(result, target)
        else:
            lease.image = self._image(result, target)
            lease.pending = None
        if prior is not None:
            self._drops.put(prior.result["handle"])
            self._drain()
        self._receipt(
            target,
            ids,
            result["chunks"],
            "layer-prefill" if additions or not handle else "direct-decode",
        )

    def _images(self, history, offset=0):
        from context_time_travel.vision_execution import placements

        return [
            dict(
                offset=p["start"] + offset,
                height=p["grid_height"],
                width=p["grid_width"],
                sha256=p["embedding_sha256"],
                **(
                    {"modality": "video"}
                    if p["pad_token"] == self._video_token_id
                    else {}
                ),
            )
            for p in placements(history)
        ]

    def _receipt(self, target, ids, chunks, operator):
        from context_time_travel.execution_receipt import tokens_digest

        receipt = {
            "operator": operator,
            "position": len(target) - len(ids),
            "count": len(ids),
            "tokens_sha256": tokens_digest(ids),
            "chunks": chunks,
        }
        if self._mixed:
            from context_time_travel.vision_execution import input_binding

            receipt.update(inputs_sha256=target.digest, **input_binding(target))
        self.last_execution_receipt = receipt
        self.preceding_receipts = ()

    def logits(self, lease):
        return self.export(lease).frontier

    @contextmanager
    def native_turn(self, lease, first, allowed):
        image = self.export(lease)
        self._rpc(PCCWorker.pcc_turn_begin, image.handle, first, allowed)
        try:
            yield
        finally:
            self._rpc(PCCWorker.pcc_turn_drop)

    def next_turn_token(self, lease):
        self._require_lease(lease)
        return self._rpc(PCCWorker.pcc_turn_next)

    @contextmanager
    def generate_request(self, lease, max_steps):  # unref: ignore[unused-method]
        """PCC's greedy iterator acknowledges each token after its forward."""
        source = self.export(lease)
        if type(max_steps) is not int or not 0 < max_steps <= self._capacity - len(
            source.history
        ):
            raise ValueError("Invalid greedy request budget")
        first = source.frontier.index(max(source.frontier))

        def consumed():
            tokens = []
            token = first
            while True:
                tokens.append(token)
                if len(tokens) == max_steps or self.is_eog(token):
                    self.finish_turn(lease, tokens)
                    yield token
                    return
                following = self.next_turn_token(lease)
                yield token
                token = following

        with self.native_turn(lease, first, None), closing(consumed()) as request:
            yield request

    def finish_turn(self, lease, tokens):
        parent = self.export(lease)
        pos = len(parent.history)
        result = self._rpc(PCCWorker.pcc_turn_finish)
        lease.image = self._image(result, parent.history + tuple(tokens))
        if "verified_target_tokens" in result:
            self.last_native_request = {
                "verified_target_tokens": result["verified_target_tokens"]
            }
        self._receipt(
            lease.image.history,
            tokens,
            result["chunks"]
            if "verified_target_tokens" in result
            else [[pos + i, 1] for i in range(len(tokens))],
            self.profile["execution"].get("speculative_operator", "direct-decode"),
        )

    def export(self, lease):
        self._require_lease(lease)
        if lease.pending is not None:
            result, history = lease.pending.result, lease.pending.history
            result["frontier"] = self._rpc(PCCWorker.pcc_frontier, result["handle"])
            lease.image = self._image(result, history)
            lease.pending = None
        if lease.image is None:
            raise ValueError("No consumed vLLM frontier")
        return lease.image

    def restore(
        self, lease: _Lease, state: bytes | _ResidentImage, *, history, frontier
    ):
        self._require_lease(lease)
        if not self._mixed:
            history = tuple(history)
        if isinstance(state, _ResidentImage):
            if (
                self._handles.get(state.handle) is not state
                or state.history != history
                or state.frontier != frontier
            ):
                raise ValueError("Resident image differs from the PCC snapshot")
            lease.image = state
        elif isinstance(state, bytes) and state:
            raw = struct.pack(f"<{self.vocab_size}f", *frontier)
            with tempfile.TemporaryDirectory(prefix="vllm-pcc-") as stage:
                path = Path(stage) / "state.safetensors"
                path.write_bytes(state)
                result = self._rpc(
                    PCCWorker.pcc_load,
                    str(path),
                    list(history.native_tokens if self._mixed else history),
                    hashlib.sha256(raw).hexdigest(),
                    self.profile["execution_profile_id"],
                    history.digest if self._mixed else None,
                    self._images(history) if self._mixed else [],
                )
            lease.image = self._image(result, history)
        else:
            raise ValueError("Unknown PCC image type")
        if lease.pending is not None:
            self._drops.put(lease.pending.result["handle"])
            lease.pending = None
        return lease.image

    def serialize(self, lease, state):
        if state is not self.export(lease):
            raise ValueError("PCC lease does not own the requested snapshot")
        with tempfile.TemporaryDirectory(prefix="vllm-pcc-") as stage:
            path = Path(stage) / "state.safetensors"
            self._rpc(
                PCCWorker.pcc_save,
                state.handle,
                str(path),
                self.profile["execution_profile_id"],
                state.history.digest if self._mixed else None,
            )
            return path.read_bytes()

    def work_counters(self):
        with self._lock:
            self._drain()
            return self._rpc(PCCWorker.pcc_stats)

    def release_checkpoints(self):  # unref: ignore[unused-method]
        # PCC drops its cache entries before requesting native reclamation.
        with self._lock:
            self._drain()

    def clear_cached_histories(self):  # unref: ignore[unused-method]
        self.release_checkpoints()

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._engine.llm_engine.engine_core.shutdown()
                finally:
                    if self._adapter_dir is not None:
                        self._adapter_dir.cleanup()
