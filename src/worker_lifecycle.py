"""In-process, manager-owned worker lifecycle fencing for gateway control."""

import asyncio
from dataclasses import dataclass, field
from uuid import uuid4

from .vllm_engine import VLLMEngine


class LifecycleError(RuntimeError):
    """A lifecycle operation is stale or conflicts with current worker state."""


@dataclass(frozen=True)
class OwnerLease:
    instance_id: str
    epoch: str
    fence: int
    _token: str = field(repr=False)


@dataclass
class Pin:
    worker_id: str
    generation: int
    request_id: str
    owner: OwnerLease
    prepared: dict | None = None
    preparing: bool = False
    possible_dispatch: bool = False


class WorkerLifecycle:
    """Control-only owner and generation fences; admission capacity stays native."""

    def __init__(self, manager):
        self.manager = manager
        self.epoch = uuid4().hex
        self.fence = 0
        self.owner = None
        self.transferred = False
        self.draining = set()
        self._drain_tasks = {}
        self.quarantined = set()
        self.pins = {}
        self.generations = {worker_id: [] for worker_id in manager.workers}

    def _owned(self, lease):
        if lease is not self.owner or lease.epoch != self.epoch or lease.fence != self.fence:
            raise LifecycleError("Stale lifecycle owner.")
        if self.manager.closing:
            raise LifecycleError("Worker manager is closing.")

    def _worker(self, worker_id):
        try:
            return self.manager.workers[worker_id]
        except KeyError:
            raise LifecycleError("Unknown worker.") from None

    def _ready(self, worker_id, worker):
        return (not self.manager.closing and worker.state == "ready"
                and worker_id not in self.draining and worker_id not in self.quarantined)

    def acquire(self, instance_id):
        if self.manager.mode != "local":
            raise LifecycleError("Lifecycle ownership requires co-located managed workers.")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("Owner instance ID must be a non-empty string.")
        if self.manager.closing or self.owner is not None or self.pins:
            raise LifecycleError("Worker pool is already owned or has outstanding pins.")
        if not self.transferred and (not self.manager.accepting or any(
                w.active or w.queue for w in self.manager.workers.values())):
            raise LifecycleError("Native admission is not quiescent.")
        lease = OwnerLease(instance_id, self.epoch, self.fence + 1, uuid4().hex)
        # No await between quiescence validation, native admission fencing, and ownership.
        self.manager.accepting = False
        self.transferred = True
        self.fence = lease.fence
        self.owner = lease
        return lease

    def disconnect(self, lease):
        if lease is not self.owner:
            return
        self.owner = None
        self.fence += 1
        for pin in self.pins.values():
            self.quarantined.add(pin.worker_id)

    def manager_stopping(self):
        if self.owner is not None:
            self.owner = None
            self.fence += 1
        self.quarantined.update(pin.worker_id for pin in self.pins.values())

    def pin(self, lease, worker_id, generation, request_id):
        self._owned(lease)
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Request ID must be a non-empty string.")
        worker = self._worker(worker_id)
        if type(generation) is not int or generation != worker.generation or not self._ready(worker_id, worker):
            raise LifecycleError("Worker generation is not ready.")
        key = (worker_id, request_id)
        existing = self.pins.get(key)
        if existing is not None:
            if existing.owner is lease and existing.generation == generation:
                return existing
            raise LifecycleError("Request already has a lifecycle pin.")
        pin = Pin(worker_id, generation, request_id, lease)
        self.pins[key] = pin
        return pin

    def _remove_unexecuted_pin(self, key, pin):
        if self.pins.get(key) is pin and not pin.possible_dispatch:
            self.pins.pop(key, None)
            if not any(item.worker_id == pin.worker_id for item in self.pins.values()):
                self.quarantined.discard(pin.worker_id)

    async def prepare(self, lease, worker_id, generation, request_id, model, messages, max_tokens):
        self._owned(lease)
        pin = self.pins.get((worker_id, request_id))
        worker = self._worker(worker_id)
        if (pin is None or pin.owner is not lease or pin.generation != generation
                or pin.preparing or pin.prepared is not None
                or worker.generation != generation or not self._ready(worker_id, worker)):
            raise LifecycleError("Request pin is not preparable.")
        pin.preparing = True
        try:
            prepared = await worker.engine.prepare(model, messages, max_tokens)
        except BaseException:
            pin.preparing = False
            self._remove_unexecuted_pin((worker_id, request_id), pin)
            raise
        pin.preparing = False
        # Recheck after arbitrary tokenizer work; late results cannot revive a stale pin.
        try:
            self._owned(lease)
        except LifecycleError:
            self._remove_unexecuted_pin((worker_id, request_id), pin)
            raise
        if (self.pins.get((worker_id, request_id)) is not pin
                or worker.generation != generation or not self._ready(worker_id, worker)):
            self._remove_unexecuted_pin((worker_id, request_id), pin)
            raise LifecycleError("Worker changed during preparation.")
        pin.prepared = prepared
        return prepared

    def authorize_dispatch(self, lease, worker_id, generation, request_id):
        self._owned(lease)
        worker = self._worker(worker_id)
        pin = self.pins.get((worker_id, request_id))
        if (pin is None or pin.owner is not lease or pin.generation != generation
                or pin.prepared is None or pin.possible_dispatch or worker.generation != generation
                or not self._ready(worker_id, worker)):
            raise LifecycleError("Dispatch authorization is not current.")
        # Record possible execution synchronously before granting permission.
        pin.possible_dispatch = True
        return pin

    def release(self, lease, worker_id, request_id, *, completed=False):
        pin = self.pins.get((worker_id, request_id))
        if pin is None:
            return False
        if pin.owner is not lease:
            raise LifecycleError("Pin belongs to another owner.")
        if pin.possible_dispatch and not completed and pin.generation not in self.generations[worker_id]:
            return False
        self.pins.pop((worker_id, request_id), None)
        if not any(item.worker_id == worker_id for item in self.pins.values()):
            self.quarantined.discard(worker_id)
        return True

    async def drain(self, worker_id, *, lease=None):
        if lease is not None:
            self._owned(lease)
        worker = self._worker(worker_id)
        task = self._drain_tasks.get(worker_id)
        if task is not None and task.done() and (
                task.cancelled() or task.exception() is not None):
            task = None
            self._drain_tasks.pop(worker_id, None)
        if task is None:
            generation = worker.generation
            self.draining.add(worker_id)
            self.quarantined.add(worker_id)
            task = asyncio.create_task(self._drain_worker(worker_id, worker, generation))
            self._drain_tasks[worker_id] = task
        return await asyncio.shield(task)

    def _termination_proven(self, worker, stop_succeeded=False):
        if isinstance(worker.engine, VLLMEngine):
            cleanup = worker.engine.metadata.get("cleanup", {})
            return (cleanup.get("stopped") is True and worker.engine.process is None)
        # Local CPU engines must return from stop only after the managed process is gone.
        return stop_succeeded and not worker.engine.is_alive()

    async def _drain_worker(self, worker_id, worker, generation):
        try:
            stop_succeeded = False
            try:
                await self.manager._stop_worker(worker)
                stop_succeeded = True
            except BaseException:
                if not self._termination_proven(worker):
                    raise
            if not self._termination_proven(worker, stop_succeeded):
                raise RuntimeError("Worker process-group termination is unproven.")
        except BaseException:
            self.quarantined.add(worker_id)
            raise
        self.generations[worker_id].append(generation)
        worker.generation = generation + 1
        for key, pin in list(self.pins.items()):
            if pin.worker_id == worker_id and pin.generation == generation:
                self.pins.pop(key)
        self.draining.discard(worker_id)
        self.quarantined.discard(worker_id)
        return worker.generation

    def snapshot(self):
        return {
            "epoch": self.epoch,
            "fence": self.fence,
            "owner": self.owner.instance_id if self.owner else None,
            "ready": not self.manager.closing and any(
                self._ready(worker_id, worker) for worker_id, worker in self.manager.workers.items()),
            "workers": {worker_id: {
                "generation": worker.generation,
                "state": worker.state,
                "ready": self._ready(worker_id, worker),
                "draining": worker_id in self.draining,
                "quarantined": worker_id in self.quarantined,
                "pins": sum(pin.worker_id == worker_id for pin in self.pins.values()),
                "retired_generations": tuple(self.generations[worker_id]),
            } for worker_id, worker in self.manager.workers.items()},
        }
