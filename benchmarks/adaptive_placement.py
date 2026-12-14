"""Experimental queue-observed D/B controller used only by placement benchmarks."""

import asyncio
import secrets

from benchmarks.placement_policy import Observation, QueuePolicy


class AdaptiveController:
    """One sampler and one serialized operation task for one adaptive arm."""

    def __init__(self, manager, adapter, executor, *, experiment_id, block, origin):
        self.manager = manager
        self.adapter = adapter
        self.executor = executor
        self.experiment_id = experiment_id
        self.block = block
        self.origin = origin
        self.clock = asyncio.get_running_loop().time
        self.policy = QueuePolicy()
        self.stop = asyncio.Event()
        self.decisions = []
        self.operations = []
        self.resource_samples = []
        self.task = None
        self.operation_task = None
        self.closing = False
        self.failure = None

    def start(self):
        if self.task is not None:
            raise RuntimeError("Controller has already started.")
        self.task = asyncio.create_task(self._run(), name="adaptive-placement-controller")

    async def close(self):
        self.closing = True
        try:
            if self.operation_task is not None:
                await self.operation_task
        finally:
            self.stop.set()
            if self.task is not None:
                await self.task
        if self.failure is not None and self.manager.active_placement not in {"D", "B"}:
            raise RuntimeError("Adaptive controller could not prove a safe placement.")

    async def _observe(self, elapsed):
        placement = self.manager.active_placement
        snapshot = self.manager.snapshot()
        expected = {"small-0", "large-0"} | ({"small-1"} if placement == "B" else set())
        members = frozenset(self.manager.active_worker_ids)
        workers = snapshot.get("workers", {})
        healthy = (members == expected and all(
            workers.get(worker_id, {}).get("state") == "ready"
            and self.manager.workers[worker_id].engine.is_alive()
            for worker_id in expected
        ))
        lifecycle = self.manager.lifecycle.snapshot().get("workers", {})
        healthy = healthy and all(
            lifecycle.get(worker_id, {}).get("generation") == self.manager.workers[worker_id].generation
            and lifecycle.get(worker_id, {}).get("ready") is True
            and lifecycle.get(worker_id, {}).get("quarantined") is False
            and lifecycle.get(worker_id, {}).get("draining") is False
            for worker_id in expected
        )
        # The adapter performs fresh identity and health verification before every live
        # transition. Here, unknown vLLM identity invalidates a sample used for control.
        for worker_id in expected:
            worker = self.manager.workers[worker_id]
            if worker.engine.__class__.__name__ == "VLLMEngine":
                identity = self.manager.runtime_identity.get((worker_id, worker.generation))
                healthy = healthy and isinstance(identity, dict)
        active = sum(workers[worker_id]["in_flight"] for worker_id in expected
                     if worker_id.startswith("small-"))
        queued = sum(workers[worker_id]["queued"] for worker_id in expected
                     if worker_id.startswith("small-"))
        generations = tuple(sorted((worker_id, self.manager.workers[worker_id].generation)
                                   for worker_id in expected))
        metrics = self.manager.metrics()
        physical = metrics.get("physical_gpus", [])
        self.resource_samples.append({
            "at": elapsed,
            "gpu": [{key: item.get(key) for key in
                     ("physical_gpu_uuid", "utilization_percent", "memory_used_bytes",
                      "memory_total_bytes", "telemetry")} for item in physical],
            "coverage_available": bool(physical) and all(
                row.get("telemetry") == "available" for row in physical),
        })
        return Observation(elapsed, placement, members, bool(healthy), active, queued, generations)

    async def _run_operation(self, decision):
        target = decision.target
        operation_id = (f"adaptive-{self.experiment_id}-block-{self.block}-"
                        f"attempt-{self.policy.attempts}-{secrets.token_hex(8)}")
        started = self.clock()
        budget = self.policy.profile.add_seconds if target == "B" else self.policy.profile.remove_seconds
        source = self.manager.active_placement
        # Fresh identity check immediately before execution prevents stale observations
        # from authorizing a transition.
        fresh = await self.adapter._target_is_fresh(source, {})
        if not fresh:
            result = {"mode": "live", "status": "rejected", "reason": "source_not_fresh",
                      "operation_id": operation_id, "placement": self.manager.active_placement}
        else:
            result = await self.executor.execute_live(
                target, self.adapter, operation_id=operation_id, deadline=started + budget
            )
        terminal = self.clock()
        succeeded = result.get("status") == "succeeded" and self.manager.active_placement == target
        receipt = self.manager.placement_receipts.get(operation_id, {})
        committed_at = receipt.get("committed_at_monotonic")
        if type(committed_at) not in (int, float):
            committed_at = terminal
        operation = {
            "operation_id": operation_id, "source": source, "target": target,
            "started_at_s": started - self.origin, "finished_at_s": terminal - self.origin,
            "duration_s": terminal - started, "status": result.get("status"),
            "committed_at_s": committed_at - self.origin if succeeded else None,
            "reason_code": result.get("reason") if isinstance(result.get("reason"), str) else None,
            "result_placement": self.manager.active_placement,
        }
        self.operations.append(operation)
        self.policy.settled(committed_at - self.origin if succeeded else terminal - self.origin,
                            succeeded=succeeded)
        if not succeeded:
            self.failure = operation
            # Continue only if the adapter has restored a verified known layout.
            restored = result.get("status") == "rolled_back" and await self.adapter._target_is_fresh(source, {})
            if not restored:
                self.stop.set()

    async def _run_operation_safe(self, decision):
        try:
            await self._run_operation(decision)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failure = {"reason_code": type(error).__name__, "at_s": self.clock() - self.origin}
            self.policy.settled(self.clock() - self.origin, succeeded=False)
            self.stop.set()

    async def _run(self):
        next_tick = self.clock()
        while not self.stop.is_set():
            elapsed = self.clock() - self.origin
            try:
                observation = await self._observe(elapsed)
                decision = self.policy.observe(observation) if not self.closing else None
                if decision is not None:
                    self.decisions.append(decision.to_dict())
                    if decision.action == "transition":
                        self.operation_task = asyncio.create_task(
                            self._run_operation_safe(decision), name="adaptive-placement-operation")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.failure = {"reason_code": type(error).__name__, "at_s": elapsed}
                self.stop.set()
            if self.stop.is_set():
                break
            next_tick += self.policy.profile.sample_seconds
            delay = next_tick - self.clock()
            if delay <= 0:
                # A delayed observation is missing data. Skip missed ticks rather
                # than backfilling samples or running an unbounded catch-up loop.
                next_tick = self.clock() + self.policy.profile.sample_seconds
                delay = self.policy.profile.sample_seconds
            try:
                await asyncio.wait_for(self.stop.wait(), delay)
                break
            except TimeoutError:
                pass
        if self.failure is not None and self.manager.active_placement not in {"D", "B"}:
            raise RuntimeError("Adaptive controller could not prove a safe placement.")
