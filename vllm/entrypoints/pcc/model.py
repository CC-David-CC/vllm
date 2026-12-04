# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCC's branching model with explicit reconstruction for vLLM text histories."""

import hashlib
import os
import struct
import time
from concurrent.futures import CancelledError

from context_time_travel import controller
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError, InvalidOperation, _json_bytes


class PCCBranchingModel(BranchingModel):
    def rebuild_materialization(
        self,
        snapshot,
        *,
        artifacts=None,
        reencode=None,
        cancelled=None,
        grammar_engine=None,
    ):
        """Replay the canonical root as prefill and its text extensions as decode."""
        self.store.authorize(snapshot, "materialize")
        if any(x is not None for x in (artifacts, reencode, grammar_engine)):
            raise InvalidOperation(
                "The vLLM reconstruction profile supports text inputs"
            )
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
            root, history = self.store.lineage(snapshot)
            history = tuple(history)
            execution = self.profile["execution"]
            if not 0 < len(history) <= execution["capacity"] or any(
                type(t) is not int or not 0 <= t < self.backend.vocab_size
                for t in history
            ):
                raise InvalidOperation("Invalid vLLM token history")
            record = self.store.get_snapshot(snapshot)
            if record["model_contract_id"] != self.profile["model_contract_id"]:
                raise IntegrityError("Snapshot model contract mismatch")
            decoder = controller._validated_state(record["controller"])
            if decoder.get("status") != "idle" and (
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
                    segments.append(node["inputs"])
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
                    self.backend.consume(lease, segment)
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
