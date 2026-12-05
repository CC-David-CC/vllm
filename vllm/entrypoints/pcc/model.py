# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCC's branching model with explicit reconstruction for vLLM histories."""

import hashlib
import os
import struct
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass, field

from context_time_travel import controller
from context_time_travel.input_spans import InputHistory
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError, InvalidOperation, _json_bytes


@dataclass(frozen=True)
class TurnResult:
    snapshot_id: str
    token_ids: tuple[int, ...]
    interrupted: bool
    logits: tuple[float, ...] = field(repr=False)


class PCCBranchingModel(BranchingModel):
    def _completed_schedule(self, prior, history):
        return super()._completed_schedule(
            (*prior, *self.backend.preceding_receipts), history
        )

    def generate_turn(self, snapshot, max_tokens, *, on_token=None, interrupted=None):
        """Stream accepted tokens and publish one consumed checkpoint in RAM."""
        if type(max_tokens) is not int or max_tokens < 0:
            raise ValueError("Expected a nonnegative native turn budget")
        self.store.authorize(snapshot, "append")
        decoder = self.controller(snapshot)
        stopped = interrupted is not None and interrupted()
        if not max_tokens or stopped or decoder["status"] == "stopped":
            return TurnResult(snapshot, (), bool(stopped), self.next_logits(snapshot))
        if decoder.get("schema") != 1 or decoder["status"] != "active":
            raise InvalidOperation("A native turn requires an active text controller")
        policy = decoder["policy"]
        allowed = policy["allowed"]
        if (
            policy["grammar"] is not None
            or policy["repetition_penalty"] != 1
            or (policy["temperature"] != 0 and len(allowed) != 1)
        ):
            raise InvalidOperation(
                "Native turns currently support greedy or forced text"
            )
        history = self.history(snapshot)
        if len(history) + max_tokens > self.profile["execution"]["capacity"]:
            raise InvalidOperation("Native turn exceeds the model context")
        native_allowed = None if len(allowed) == self.backend.vocab_size else allowed
        tokens = []
        with self.materialize(snapshot) as (lease, frontier):
            token, decoder = controller.choose(frontier, decoder)
            with self.backend.native_turn(lease, token, native_allowed):
                while True:
                    tokens.append(token)
                    decoder = controller._consume_owned(
                        decoder,
                        token,
                        self.backend.piece(token),
                        self.backend.is_eog(token),
                    )
                    if on_token is not None:
                        on_token(token)
                    stopped = interrupted is not None and interrupted()
                    if (
                        stopped
                        or len(tokens) == max_tokens
                        or decoder["status"] == "stopped"
                    ):
                        break
                    token = self.backend.next_turn_token(lease)
                    if policy["temperature"] != 0:
                        # A forced categorical draw still advances the HMAC cursor.
                        expected, decoder = controller.choose({token: 0.0}, decoder)
                        if token != expected:
                            raise IntegrityError(
                                "Native token differs from forced support"
                            )
                self.backend.finish_turn(lease, tokens)
                self._lease_fault("after_token_consume")
                history += tuple(tokens)
                schedule = self._completed_schedule(
                    self.cache[snapshot].execution_schedule, history
                )
                saved = self._save(lease, history, schedule)
            target = self._publish_feed(snapshot, tuple(tokens), decoder, saved)
        return TurnResult(target, tuple(tokens), bool(stopped), saved.frontier)

    def rebuild_materialization(
        self,
        snapshot,
        *,
        artifacts=None,
        reencode=None,
        cancelled=None,
        grammar_engine=None,
    ):
        """Replay the original operator boundaries from canonical input history."""
        self.store.authorize(snapshot, "materialize")
        if cancelled is not None and not callable(cancelled):
            raise InvalidOperation("Cancellation check must be callable")

        def check_cancelled():
            if cancelled is not None and cancelled():
                raise CancelledError("vLLM history reconstruction cancelled")

        def require_missing():
            manifest = self.checkpoint_directory / (snapshot + ".json")
            if snapshot in self.cache or os.path.lexists(manifest):
                raise InvalidOperation(
                    "A retained materialization must be validated and reused"
                )

        check_cancelled()
        started = time.monotonic()
        with self.store.read_lease(snapshot):
            require_missing()
            record = self.store.get_snapshot(snapshot)
            mixed = record["schema"] == 2
            if mixed:
                root, spans = self.store.input_lineage(snapshot)
                history = InputHistory(spans)
            else:
                if artifacts is not None or reencode is not None:
                    raise InvalidOperation(
                        "Plain text reconstruction received image artifacts"
                    )
                root, tokens = self.store.lineage(snapshot)
                history = tuple(tokens)
            execution = self.profile["execution"]
            native_tokens = history.native_tokens if mixed else history
            if not 0 < len(history) <= execution["capacity"] or any(
                type(t) is not int or not 0 <= t < self.backend.vocab_size
                for t in native_tokens
            ):
                raise InvalidOperation("Invalid vLLM token history")
            if record["model_contract_id"] != self.profile["model_contract_id"]:
                raise IntegrityError("Snapshot model contract mismatch")
            decoder = controller._validated_state(record["controller"])
            if decoder.get("schema") == 3:
                from context_time_travel.min_p import supports_policy

                if decoder["policy"]["eos_tokens"] != execution[
                    "eos_tokens"
                ] or not supports_policy(
                    execution.get("sampling_protocol"), decoder["policy"]
                ):
                    raise InvalidOperation(
                        "Saved sampler differs from the vLLM profile"
                    )
            if decoder.get("constraint") is not None:
                if decoder["schema"] not in (2, 3):
                    raise InvalidOperation("Unsupported vLLM grammar controller")
                if grammar_engine is None:
                    raise InvalidOperation("Reconstruction requires the saved grammar")
                self.backend.validate_grammar_engine(grammar_engine)
                if list(grammar_engine.eos_tokens) != execution["eos_tokens"]:
                    raise InvalidOperation(
                        "Grammar stop tokens differ from the execution profile"
                    )
                grammar_engine.restore(decoder, self._text_history(history))
            elif grammar_engine is not None:
                raise InvalidOperation("Plain text reconstruction received a grammar")
            elif decoder.get("schema") == 3:
                from context_time_travel.sampled_controller import PlainSamplingSession

                PlainSamplingSession.restore(
                    decoder,
                    self._text_history(history),
                    self.backend.vocab_size,
                    self.backend.piece,
                    self.backend.is_eog,
                )
            elif decoder.get("status") != "idle" and (
                decoder.get("schema") != 1
                or decoder.get("status") not in ("active", "stopped")
            ):
                raise InvalidOperation("Unsupported vLLM reconstruction controller")

            # Controller-only snapshots own no additional model positions.
            segments = []
            cursor = snapshot
            while True:
                node = self.store.get_snapshot(cursor)
                if node["inputs"]:
                    segments.append(
                        InputHistory(node["inputs"]) if mixed else node["inputs"]
                    )
                if cursor == root:
                    break
                cursor = node["parent"]
            if not segments or sum(map(len, segments)) != len(history):
                raise IntegrityError(
                    "Snapshot segments differ from the canonical history"
                )

            with self.backend.lease() as lease:
                require_missing()
                before = self.backend.work_counters()
                schedule = []
                for segment in reversed(segments):
                    check_cancelled()
                    if mixed:
                        with self._input_artifacts(
                            segment, artifacts, reencode
                        ) as payloads:
                            self.backend.consume_inputs(
                                lease, segment.spans, embeddings=payloads
                            )
                    else:
                        self.backend.consume(lease, segment)
                    schedule.extend(self.backend.preceding_receipts)
                    schedule.append(self.backend.last_execution_receipt)
                check_cancelled()
                _, validate = self._schedule_contract()
                digest = validate(schedule, history, execution["prefill_chunk"])
                saved = self._save(lease, history, schedule)
                after = self.backend.work_counters()
                forwarded = after["forward_tokens"] - before["forward_tokens"]
                if saved.consumed != len(history) or forwarded != len(history):
                    raise IntegrityError("Incomplete vLLM history reconstruction")
                receipt = dict(
                    snapshot=snapshot,
                    source_kind="recomputed-history",
                    prior_computation_preserved=False,
                    durable=False,
                    consumed=len(history),
                    **self._checkpoint_position_binding(history),
                    model_contract_id=saved.model_contract_id,
                    execution_profile_id=saved.execution_profile_id,
                    schedule_sha256=digest,
                    controller_sha256=hashlib.sha256(_json_bytes(decoder)).hexdigest(),
                    frontier_sha256=hashlib.sha256(
                        struct.pack(f"<{len(saved.frontier)}f", *saved.frontier)
                    ).hexdigest(),
                    forward_tokens=forwarded,
                    counter_deltas={
                        key: value - before[key] for key, value in after.items()
                    },
                    native_pid=self.backend.native_pid,
                    seconds=time.monotonic() - started,
                )
                require_missing()
                self.cache[snapshot] = saved
                return receipt
