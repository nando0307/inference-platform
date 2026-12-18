"""In-process, manager-owned worker lifecycle fencing for gateway control."""

import asyncio
import errno
import fcntl
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from contextlib import ExitStack
from pathlib import Path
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
        self.control_listeners = set()
        # GPU UUIDs are physical resource identities, independent of ports, worker names,
        # pool membership, and host aliases. Lock each resource to cover partial overlap.
        self._resources = sorted({row.gpu_uuid for row in manager.config.workers})
        state_root = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        self._state_dir = state_root / "inference-platform" / "worker-lifecycle"
        self._resource_keys = {resource: hashlib.sha256(resource.encode()).hexdigest()
                               for resource in self._resources}
        self._lock_file = None
        self._started = False
        self._recovery_required = False
        self._current_generations = {}
        self.epoch = uuid4().hex
        self.fence = 0
        self.owner = None
        self.transferred = False
        self.draining = set()
        self._drain_tasks = {}
        self.quarantined = set()
        self.pins = {}
        self.generations = {worker_id: [] for worker_id in manager.workers}

    def _acquire_pool_lock(self):
        if self._lock_file is not None:
            return True
        self._state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self._state_dir, 0o700)
        locks = ExitStack()
        try:
            for key in sorted(self._resource_keys.values()):
                lock_file = locks.enter_context((self._state_dir / f"gpu-{key}.lock").open("a+"))
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            # V1 journals cannot identify which GPUs they protect. During upgrade,
            # fail closed on any live legacy manager or unresolved legacy group.
            legacy_paths = {path.with_suffix(".lock")
                            for pattern in ("*.lock", "*.json")
                            for path in self._state_dir.glob(pattern)
                            if not path.name.startswith("gpu-")}
            for path in sorted(legacy_paths):
                with path.open("a+") as legacy_lock:
                    fcntl.flock(legacy_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    journal = path.with_suffix(".json")
                    if journal.exists():
                        state = self._load_journal(journal, version=1, identity=path.stem)
                        if any(not isinstance(record, dict) or not self._group_is_gone(record.get("pgid"))
                               for record in state.values()):
                            self._recovery_required = True
                            locks.close()
                            return False
                        journal.unlink(missing_ok=True)
                        self._sync_directory()
        except OSError as error:
            locks.close()
            if error.errno in (errno.EACCES, errno.EAGAIN):
                self._recovery_required = True
                return False
            raise
        except BaseException:
            locks.close()
            raise
        self._lock_file = locks
        return True

    def _load_journal(self, path, *, version, identity):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            raise LifecycleError("Worker lifecycle journal is unreadable.") from error
        if (not isinstance(state, dict) or state.get("version") != version
                or state.get("pool") != identity or not isinstance(state.get("workers"), dict)):
            raise LifecycleError("Worker lifecycle journal is invalid.")
        return state["workers"]

    def _read_journal(self):
        workers = {}
        for resource, key in self._resource_keys.items():
            records = self._read_resource_journal(resource, key)
            if workers.keys() & records.keys():
                raise LifecycleError("Worker lifecycle journal has duplicate worker IDs.")
            workers.update(records)
        return workers

    def _read_resource_journal(self, resource, key):
        records = self._load_journal(self._state_dir / f"gpu-{key}.json", version=2, identity=key)
        if any(not isinstance(record, dict) or record.get("resource") != resource
               for record in records.values()):
            raise LifecycleError("Worker lifecycle journal resource is invalid.")
        return records

    def _sync_directory(self):
        directory = os.open(self._state_dir, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _write_journal(self, workers):
        if self._lock_file is None:
            raise LifecycleError("Worker pool lock is not held.")
        if any(not isinstance(record, dict) or record.get("resource") not in self._resource_keys
               for record in workers.values()):
            raise LifecycleError("Worker lifecycle journal resource is invalid.")
        for resource, key in self._resource_keys.items():
            records = {worker_id: record for worker_id, record in workers.items()
                       if record["resource"] == resource}
            self._write_resource_journal(key, records)

    def _write_resource_journal(self, key, records):
        if self._lock_file is None:
            raise LifecycleError("Worker pool lock is not held.")
        path = self._state_dir / f"gpu-{key}.json"
        if not records:
            path.unlink(missing_ok=True)
            self._sync_directory()
            return
        payload = json.dumps({"version": 2, "pool": key, "workers": records},
                             sort_keys=True, separators=(",", ":")).encode() + b"\n"
        fd, name = tempfile.mkstemp(dir=self._state_dir, prefix=".lifecycle-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, path)
            self._sync_directory()
        finally:
            if os.path.exists(name):
                os.unlink(name)

    @staticmethod
    def _group_is_gone(pgid):
        if type(pgid) is not int or pgid <= 0:
            return False
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False

    def begin_manager(self):
        self.manager.accepting = False
        if self._started:
            return not self._recovery_required
        return self.recover()

    def recover(self):
        """Allow startup only after every journaled prior process group is absent."""
        if self._started:
            return True
        if not self._acquire_pool_lock():
            return False
        unresolved = False
        # Recover each physical resource separately: former disjoint pools may
        # have reused worker IDs before being combined into this configuration.
        for resource, key in self._resource_keys.items():
            workers = self._read_resource_journal(resource, key)
            remaining = {worker_id: record for worker_id, record in workers.items()
                         if not self._group_is_gone(record.get("pgid"))}
            self._write_resource_journal(key, remaining)
            unresolved = unresolved or bool(remaining)
        self._recovery_required = unresolved
        self._started = not unresolved
        return self._started

    def worker_starting(self, worker):
        if not self._started or self._recovery_required:
            raise LifecycleError("Worker pool recovery is required before startup.")
        if worker.stop_task is not None and not worker.stop_task.done():
            raise LifecycleError("Previous generation is still stopping.")
        workers = self._read_journal()
        if worker.definition.id in workers:
            raise LifecycleError("Worker already has an unresolved process group.")
        workers[worker.definition.id] = {"generation": worker.generation, "pgid": None,
                                          "resource": worker.definition.gpu_uuid}
        self._write_journal(workers)
        self._current_generations[worker.definition.id] = worker.generation
        worker.stop_task = None

    def worker_started(self, worker):
        worker_id = worker.definition.id
        generation = self._current_generations.get(worker_id)
        if generation is None:
            return
        process = getattr(worker.engine, "process", None)
        workers = self._read_journal()
        record = workers.get(worker_id)
        if record is None or record.get("generation") != generation:
            raise LifecycleError("Worker lifecycle journal generation changed.")
        if process is not None:
            if record.get("pgid") != process.pid:
                raise LifecycleError("Process group was not journaled at spawn.")
        # No process handle on a CPU fake is safe only after its stop is proven.

    def spawned(self, worker, process):
        """Synchronous write-ahead handoff immediately after Popen, before its first await."""
        workers = self._read_journal()
        record = workers.get(worker.definition.id)
        if (record is None or record.get("generation") != worker.generation
                or record.get("pgid") is not None or process.pid <= 0):
            raise LifecycleError("Process spawn does not match the armed generation.")
        record["pgid"] = process.pid  # start_new_session=True makes the leader its group ID.
        self._write_journal(workers)
        self.manager.emit("process_owned", worker, generation=worker.generation,
                          pid=process.pid, pgid=process.pid,
                          ownership_proven=True)

    def worker_stopped(self, worker, *, stop_succeeded=False):
        worker_id = worker.definition.id
        generation = self._current_generations.get(worker_id)
        if generation is None or not self._termination_proven(worker, stop_succeeded):
            return False
        workers = self._read_journal()
        record = workers.get(worker_id)
        if record is None or record.get("generation") != generation:
            raise LifecycleError("Worker lifecycle journal generation changed.")
        if record.get("pgid") is not None and not self._group_is_gone(record["pgid"]):
            return False
        workers.pop(worker_id, None)
        self._write_journal(workers)
        self._current_generations.pop(worker_id, None)
        self.manager.emit("generation_retired", worker, generation=generation,
                          termination_proven=True)
        return True

    def finish_manager(self):
        if self._lock_file is None:
            return False
        if self._read_journal():
            return False
        self._write_journal({})
        self._lock_file.close()
        self._lock_file = None
        self._started = False
        return True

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

    def publish_control_state(self, worker_id):
        worker = self.manager.workers.get(worker_id)
        if worker is None:
            return
        record = {"id": worker_id, "model": worker.definition.model,
                  "generation": str(worker.generation), "state": worker.state,
                  "accept_new": self._ready(worker_id, worker),
                  "allow_accepted_dispatch": self._can_finish(worker_id, worker),
                  "quarantined": worker_id in self.quarantined,
                  "retired_generations": [str(g) for g in self.generations[worker_id]]}
        for queue in tuple(self.control_listeners):
            try:
                queue.put_nowait(record)
            except asyncio.QueueFull:
                while not queue.empty():
                    queue.get_nowait()
                    queue.task_done()
                queue.put_nowait(None)

    def _can_finish(self, worker_id, worker):
        # Placement draining fences new pins, while accepted pins retain authority.
        return (not self.manager.closing and worker.state in {"ready", "draining"}
                and worker_id not in self.draining and worker_id not in self.quarantined)

    def acquire(self, instance_id, *, native=False):
        if self.manager.mode != "local":
            raise LifecycleError("Lifecycle ownership requires co-located managed workers.")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("Owner instance ID must be a non-empty string.")
        if (not self._started or self._recovery_required or self._lock_file is None
                or self.manager.closing or self.owner is not None or self.pins):
            raise LifecycleError("Worker pool is already owned or has outstanding pins.")
        if native:
            if not self.manager.accepting or self.transferred:
                raise LifecycleError("Native admission is fenced.")
        elif not self.transferred and (not self.manager.accepting or any(
                w.active or w.queue for w in self.manager.workers.values())):
            raise LifecycleError("Native admission is not quiescent.")
        lease = OwnerLease(instance_id, self.epoch, self.fence + 1, uuid4().hex)
        # No await between quiescence validation, native admission fencing, and ownership.
        if not native:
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
        for key, pin in list(self.pins.items()):
            if pin.possible_dispatch:
                self.quarantined.add(pin.worker_id)
            else:
                self._remove_unexecuted_pin(key, pin)

    def manager_stopping(self):
        if self.owner is not None:
            self.owner = None
            self.fence += 1
        for key, pin in list(self.pins.items()):
            if pin.possible_dispatch:
                self.quarantined.add(pin.worker_id)
            else:
                self._remove_unexecuted_pin(key, pin)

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
                or worker.generation != generation or not self._can_finish(worker_id, worker)):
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
                or worker.generation != generation or not self._can_finish(worker_id, worker)):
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
                or not self._can_finish(worker_id, worker)):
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
        entry = self._drain_tasks.get(worker_id)
        if entry is not None:
            generation, task = entry
            if generation != worker.generation:
                if not task.done():
                    raise LifecycleError("Previous generation is still draining.")
                entry = None
            elif task.done() and (task.cancelled() or task.exception() is not None):
                entry = None
            if entry is None:
                self._drain_tasks.pop(worker_id, None)
        if entry is None:
            generation = worker.generation
            self.draining.add(worker_id)
            self.quarantined.add(worker_id)
            if worker.state == "ready":
                worker.state = "draining"
            self.publish_control_state(worker_id)
            task = asyncio.create_task(self._drain_worker(worker_id, worker, generation))
            self._drain_tasks[worker_id] = (generation, task)
        return await asyncio.shield(task)

    def _termination_proven(self, worker, stop_succeeded=False):
        if isinstance(worker.engine, VLLMEngine):
            cleanup = worker.engine.metadata.get("cleanup", {})
            if cleanup.get("stopped") is True and worker.engine.process is None:
                return True
            # No process ever reached the synchronous spawn callback in this live manager.
            record = self._read_journal().get(worker.definition.id, {})
            return (worker.engine.process is None and record.get("pgid") is None
                    and record.get("generation") == worker.generation)
        # Custom engines must complete stop; leader liveness alone is insufficient.
        return stop_succeeded and not worker.engine.is_alive()

    async def _drain_worker(self, worker_id, worker, generation):
        try:
            stop_succeeded = False
            try:
                if not self._termination_proven(worker):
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
        if not self.worker_stopped(worker, stop_succeeded=stop_succeeded):
            self.quarantined.add(worker_id)
            raise RuntimeError("Worker process-group termination is unproven.")
        self.generations[worker_id].append(generation)
        worker.generation = generation + 1
        for key, pin in list(self.pins.items()):
            if pin.worker_id == worker_id and pin.generation == generation:
                self.pins.pop(key)
        self.draining.discard(worker_id)
        self.quarantined.discard(worker_id)
        self.publish_control_state(worker_id)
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
