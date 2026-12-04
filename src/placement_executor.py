"""Opt-in, in-memory simulated placement execution; no serving or GPU operations."""

import asyncio
from collections import deque
from dataclasses import dataclass, field, fields, replace
from hashlib import sha256
import json
import math
from inspect import iscoroutinefunction

from .placement_planner import History, Profile, Recommendation, Step
from .serving_config import Host, Model, ServingConfig, Worker


@dataclass(frozen=True)
class WorkerEvidence:
    generation: int
    state: str
    ready: bool
    routing: bool
    inflight: int
    observed_at: float


@dataclass(frozen=True)
class RuntimeSnapshot:
    placement: str
    workers: frozenset[str]
    evidence: dict[str, WorkerEvidence]
    memory: dict[str, float]
    observed_at: float
    memory_at: dict[str, float]
    simulated: bool = True


@dataclass(frozen=True)
class Result:
    status: str
    placement: str | None
    workers: frozenset[str] | None
    reason: str = ""
    failed_compensation: tuple[str, ...] = ()
    last_verified: RuntimeSnapshot | None = None


@dataclass
class Operation:
    origin: str
    original: frozenset[str]
    generations: dict[str, int]
    index: int = 0
    direction: str = "forward"
    rollback_index: int = -1
    intent: tuple[str, int, str, str] | None = None
    deadlines: dict[tuple, float] = field(default_factory=dict)
    rollback_attempt: int = 0
    reason: str = ""
    activation_pending: bool = False
    mutated: bool | None = False
    result: Result | None = None
    last_verified: RuntimeSnapshot | None = None


class SimulatedRuntime:
    """Independent simulated state owner; commands fence observations at commit."""

    def __init__(self, configs, placement, memory, *, clock=None, ttl_s=30):
        self.configs = configs
        self.placement = placement
        self.clock = clock or (lambda: asyncio.get_running_loop().time())
        self.ttl_s = ttl_s
        self.workers = {w.id: w for config in configs.values() for w in config.workers}
        self.members = {w.id for w in configs[placement].workers}
        now = self.clock()
        self.evidence = {id: WorkerEvidence(0, "running" if id in self.members else "stopped",
                                             id in self.members, id in self.members, 0, now)
                         for id in self.workers}
        self.memory = dict(memory)
        self.memory_at = dict.fromkeys(self.memory, now)
        self._lock = asyncio.Lock()

    async def snapshot(self):
        async with self._lock:
            return RuntimeSnapshot(self.placement, frozenset(self.members), self.evidence.copy(),
                                   self.memory.copy(), self.clock(), self.memory_at.copy())

    async def update_worker(self, worker, **fields):
        from dataclasses import replace
        async with self._lock:
            self.evidence[worker] = replace(self.evidence[worker], observed_at=self.clock(), **fields)

    async def update_memory(self, worker, value):
        async with self._lock:
            self.memory[worker] = value
            self.memory_at[worker] = self.clock()

    async def command(self, action, worker, expected: RuntimeSnapshot, *, reserve, models, deadline):
        async with self._lock:
            now = self.clock()
            if (now > deadline or any(not 0 <= now - stamp <= self.ttl_s for stamp in self.memory_at.values())
                    or not 0 <= now - expected.observed_at <= self.ttl_s
                    or self.memory_at != expected.memory_at or self.memory != expected.memory
                    or any(not 0 <= now - ev.observed_at <= self.ttl_s for ev in self.evidence.values())):
                raise ValueError("stale resource/worker evidence or phase deadline")
            if (self.placement != expected.placement or self.members != set(expected.workers)
                    or any(self.evidence[id].generation != ev.generation or
                           (self.evidence[id].state, self.evidence[id].ready, self.evidence[id].routing, self.evidence[id].inflight) !=
                           (ev.state, ev.ready, ev.routing, ev.inflight)
                           for id, ev in expected.evidence.items())):
                raise ValueError("stale worker generation or state")
            if action == "activate":
                target = {w.id for w in self.configs[worker].workers}
                if self.members != target or not all(self.evidence[id].ready and self.evidence[id].routing for id in target):
                    raise ValueError("target placement unready")
                proposed, eligible = self.members, self.members
            else:
                ev = self.evidence[worker]
                if action == "start" and ev.state == "stopped" and worker not in self.members:
                    proposed, eligible = self.members | {worker}, {id for id in self.members if self.evidence[id].routing}
                elif action == "route" and worker in self.members and ev.state == "running" and ev.ready and not ev.routing:
                    proposed, eligible = self.members, {id for id in self.members if self.evidence[id].routing} | {worker}
                elif action == "unroute" and worker in self.members and ev.state == "running" and ev.routing:
                    proposed, eligible = self.members, {id for id in self.members if self.evidence[id].routing} - {worker}
                elif action == "stop" and worker in self.members and ev.state in {"starting", "running"} and not ev.routing and ev.inflight == 0:
                    proposed, eligible = self.members - {worker}, {id for id in self.members if self.evidence[id].routing}
                else:
                    raise ValueError("invalid worker lifecycle state")
            if (any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in self.memory.values())
                    or any(sum(self.memory[id] for id in proposed if self.workers[id].gpu_uuid == gpu) > 1 - reserve + 1e-9
                           for gpu in {w.gpu_uuid for w in self.workers.values()})
                    or any(not any(self.workers[id].model == model and self.evidence[id].state == "running"
                                   and self.evidence[id].ready for id in eligible) for model in models)):
                raise ValueError("resource or required-model availability changed")
            if action == "activate":
                self.placement = worker
            elif action == "start":
                self.members.add(worker)
                self.evidence[worker] = WorkerEvidence(ev.generation + 1, "starting", False, False, 0, now)
            elif action == "route":
                self.evidence[worker] = WorkerEvidence(ev.generation, "running", True, True, ev.inflight, now)
            elif action == "unroute":
                self.evidence[worker] = WorkerEvidence(ev.generation, "running", ev.ready, False, ev.inflight, now)
            else:
                self.members.remove(worker)
                self.evidence[worker] = WorkerEvidence(ev.generation, "stopped", False, False, 0, now)


class PlacementExecutor:
    """Process-local intent journal; the adapter alone owns runtime mutations."""

    def __init__(self, configs, *, ttl_s=30, drain_timeout_s=10, startup_timeout_s=30,
                 shutdown_timeout_s=10, clock=None):
        if (not isinstance(configs, dict) or not configs
                or any(type(name) is not str or not isinstance(cfg, ServingConfig) or name != cfg.placement
                       or type(cfg.workers) is not tuple or not cfg.workers or type(cfg.models) is not dict
                       or type(cfg.hosts) is not dict or any(not isinstance(w, Worker) or type(w.id) is not str or not w.id or
                           type(w.model) is not str or type(w.gpu_uuid) is not str for w in cfg.workers)
                       or any(not isinstance(m, Model) or type(m.id) is not str for m in cfg.models.values())
                       or any(not isinstance(h, Host) for h in cfg.hosts.values())
                       for name, cfg in configs.items())
                or any(cfg.models != next(iter(configs.values())).models or
                       cfg.hosts != next(iter(configs.values())).hosts for cfg in configs.values())
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in (ttl_s, drain_timeout_s, startup_timeout_s, shutdown_timeout_s))):
            raise ValueError("invalid simulated executor configuration")
        self.configs = configs
        self.workers = {w.id: w for cfg in configs.values() for w in cfg.workers}
        self.models = {m.id for m in next(iter(configs.values())).models.values()}
        self.resources = tuple(sorted({w.gpu_uuid for w in self.workers.values()}))
        self.ttl_s, self.drain_timeout_s = ttl_s, drain_timeout_s
        self.startup_timeout_s, self.shutdown_timeout_s = startup_timeout_s, shutdown_timeout_s
        self.clock = clock or (lambda: asyncio.get_running_loop().time())
        self.journal = {}
        self.active = {}
        self.locks = {gpu: asyncio.Lock() for gpu in self.resources}
        self.events = deque(maxlen=512)

    def _emit(self, event, key, placement, worker=None, **fields):
        self.events.append({"event": event, "recommendation": key, "placement": placement,
                            "worker": worker, "simulated": True, **fields})

    def _validate(self, rec):
        if (not isinstance(rec, Recommendation) or type(rec.schema_version) is not int or rec.schema_version != 1
                or type(rec.current) is not str or rec.current not in self.configs
                or type(rec.candidate) is not str or rec.candidate not in self.configs or rec.current == rec.candidate
                or type(rec.action) is not str or rec.action != "recommend" or type(rec.reason) is not str
                or type(rec.at_s) not in (int, float) or not math.isfinite(rec.at_s) or rec.at_s < 0
                or not isinstance(rec.history, History) or type(rec.transition) is not tuple or not rec.transition
                or type(rec.profile) is not dict or set(rec.profile) != {f.name for f in fields(Profile)}
                or type(rec.profile.get("name")) is not str or type(rec.profile.get("windows")) is not int
                or type(rec.rejected) is not dict or any(type(k) is not str or k not in self.configs or type(v) is not str
                                                       for k, v in rec.rejected.items())
                or type(rec.scores) is not dict or any(type(k) is not str or k not in self.configs or not self._nonnegative(v)
                                                      for k, v in rec.scores.items())
                or rec.demand_rps is not None and (type(rec.demand_rps) is not dict
                    or set(rec.demand_rps) != self.models or any(not self._nonnegative(v) for v in rec.demand_rps.values()))
                or type(rec.provenance) is not dict or set(rec.provenance) != {"demand", "capacity", "memory"}
                or any(v not in ("assumed", "simulated", "measured") for v in rec.provenance.values())
                or not self._nonnegative(rec.transition_lost_requests)
                or type(rec.history.consecutive) is not int or rec.history.consecutive < 0
                or any(v is not None and not self._nonnegative(v) for v in
                       (rec.history.last_at_s, rec.history.last_change_s))
                or rec.history.candidate is not None and (type(rec.history.candidate) is not str
                    or rec.history.candidate not in self.configs)
                or rec.history.ewma is not None and (type(rec.history.ewma) is not dict
                    or set(rec.history.ewma) != self.models
                    or any(not self._nonnegative(v) for v in rec.history.ewma.values()))):
            raise ValueError("unsupported recommendation")
        try:
            Profile(**rec.profile)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("malformed recommendation") from error
        if any(type(step.action) is not str or type(step.worker) is not str or
               type(step.available_before) is not tuple or type(step.available_after) is not tuple or
               any(type(id) is not str for id in (*step.available_before, *step.available_after)) or
               type(step.impact_s) not in (int, float) or step.impact_s != rec.profile["transition_step_s"]
               for step in rec.transition if isinstance(step, Step)) or any(not isinstance(step, Step) for step in rec.transition):
            raise ValueError("malformed transition")
        try:
            encoded = json.dumps(rec.to_dict(), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("malformed recommendation") from error
        return sha256(encoded.encode()).hexdigest()

    @staticmethod
    def _nonnegative(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    async def _bounded(self, awaitable, deadline):
        if self.clock() > deadline:
            awaitable.close()
            raise TimeoutError("deadline exceeded")
        async with asyncio.timeout_at(deadline):
            value = await awaitable
        if self.clock() > deadline:
            raise TimeoutError("deadline exceeded")
        return value

    async def _observe(self, runtime, record=None, limit=None):
        state = await self._bounded(runtime.snapshot(), min(self.clock() + self.ttl_s, float("inf") if limit is None else limit))
        now = self.clock()
        if (not isinstance(state, RuntimeSnapshot) or state.simulated is not True
                or type(state.placement) is not str or type(state.workers) is not frozenset
                or any(type(id) is not str for id in state.workers)
                or type(state.evidence) is not dict or set(state.evidence) != set(self.workers)
                or type(state.memory) is not dict or set(state.memory) != set(self.workers)
                or type(state.memory_at) is not dict or set(state.memory_at) != set(self.workers)
                or any(type(t) not in (int, float) or not math.isfinite(t) or not 0 <= now - t <= self.ttl_s
                       for t in (state.observed_at, *state.memory_at.values()))
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                       for v in state.memory.values())
                or not state.workers <= self.workers.keys()):
            raise ValueError("unknown or stale runtime evidence")
        for id, ev in state.evidence.items():
            if (not isinstance(ev, WorkerEvidence) or type(ev.generation) is not int or ev.generation < 0
                    or type(ev.state) is not str or ev.state not in {"stopped", "starting", "running"} or type(ev.ready) is not bool
                    or type(ev.routing) is not bool or type(ev.inflight) is not int or ev.inflight < 0
                    or type(ev.observed_at) not in (int, float) or not math.isfinite(ev.observed_at)
                    or not 0 <= now - ev.observed_at <= self.ttl_s
                    or (id in state.workers) != (ev.state != "stopped")
                    or (ev.state == "stopped" and (ev.ready or ev.routing or ev.inflight))
                    or (ev.state == "starting" and (ev.ready or ev.routing))
                    or (ev.routing and (ev.state != "running" or not ev.ready))):
                raise ValueError("unknown or stale worker evidence")
        if record:
            record.last_verified = state
        return state

    def _target_ready(self, state, candidate):
        if any(state.evidence[w.id].state != "running" or not state.evidence[w.id].ready
               or not state.evidence[w.id].routing for w in self.configs[candidate].workers):
            raise ValueError("target placement unready")

    def _safe(self, state, members, reserve):
        if (any(sum(state.memory[id] for id in members if self.workers[id].gpu_uuid == gpu) > 1 - reserve + 1e-9
                for gpu in self.resources)
                or any(not any(self.workers[id].model == model and state.evidence[id].state == "running"
                               and state.evidence[id].ready and state.evidence[id].routing for id in members)
                       for model in self.models)):
            raise ValueError("resource or required-model availability changed")

    def _transition(self, rec, state):
        original = {w.id for w in self.configs[rec.current].workers}
        target = {w.id for w in self.configs[rec.candidate].workers}
        pending, removals = target - original, original - target
        members = original.copy()
        reserve = rec.profile["memory_reserve"]
        for step in rec.transition:
            options = [("add", id, members | {id}) for id in sorted(pending)] + [
                ("remove", id, members - {id}) for id in sorted(removals)]
            def feasible(group):
                return (self.models <= {self.workers[id].model for id in group} and
                        all(sum(state.memory[id] for id in group if self.workers[id].gpu_uuid == gpu)
                            <= 1 - reserve + 1e-9 for gpu in self.resources))
            choice = next(((action, id, group) for action, id, group in options if feasible(group)), None)
            if (choice is None or (step.action, step.worker) != choice[:2]
                    or step.available_before != tuple(sorted(members))
                    or step.available_after != tuple(sorted(choice[2]))):
                raise ValueError("noncanonical transition")
            members = choice[2]
            (pending if step.action == "add" else removals).remove(step.worker)
        if members != target:
            raise ValueError("transition target mismatch")
        return frozenset(original)

    async def execute_live(self, target, runtime, *, operation_id, deadline):
        """Explicit operator execution; simulated recommendations are never live inputs."""
        from .live_placement_adapter import LivePlacementAdapter, PlacementRejected

        if not isinstance(runtime, LivePlacementAdapter) or runtime.configs != self.configs:
            raise ValueError("Live execution requires the matching manager-owned adapter.")
        try:
            return await runtime.transition(target, operation_id=operation_id, deadline=deadline)
        except asyncio.CancelledError:
            raise
        except PlacementRejected as error:
            return {"mode": "live", "status": "rejected", "reason": str(error),
                    "operation_id": operation_id, "placement": runtime.manager.active_placement}
        except Exception as error:
            try:
                record = json.loads(runtime._journal.read_text())
            except (OSError, ValueError):
                record = {}
            restored = (isinstance(record, dict) and not runtime._interrupted
                        and record.get("operation_id") == operation_id
                        and record.get("phase") == "rolled_back"
                        and record.get("source") in runtime.configs
                        and operation_id not in runtime.manager.placement_receipts
                        and await runtime._target_is_fresh(record["source"], {}))
            return {"mode": "live", "status": "rolled_back" if restored else "degraded",
                    "reason": type(error).__name__, "operation_id": operation_id,
                    "placement": runtime.manager.active_placement if restored else None,
                    "last_verified": runtime.manager.active_placement}

    async def execute(self, recommendation: Recommendation, runtime):
        try:
            key = self._validate(recommendation)
        except ValueError as error:
            self._emit("placement_rejected", None, None, reason=str(error))
            return Result("rejected", None, None, str(error))
        name = recommendation.current
        def reject(reason, state=None):
            self._emit("placement_rejected", key, name, reason=reason)
            return Result("rejected", state.placement if state else None,
                          state.workers if state else None, reason, last_verified=state)
        if (not iscoroutinefunction(getattr(runtime, "snapshot", None))
                or not iscoroutinefunction(getattr(runtime, "command", None))):
            return reject("async simulated adapter required")
        if abs(self.clock() - asyncio.get_running_loop().time()) > .1:
            return reject("clock must share the event loop time base")
        acquired = []
        try:
            for resource in self.resources:
                lock = self.locks[resource]
                await lock.acquire()
                acquired.append(lock)
            group = self.resources
            record = self.journal.get(key)
            retrying = record is not None
            def phase_key(direction, index, phase):
                return ((direction, index, phase, record.rollback_attempt) if direction == "rollback" else
                        (direction, index, phase))
            retry_limit = None
            recovering = False
            renew_compensation = False
            recovery_limit = None
            phase_context = record.intent if record and not record.result else None
            if record and not record.result and phase_context is None:
                direction = record.direction
                index = record.index if direction == "forward" else record.rollback_index
                if index == len(recommendation.transition) or index < 0:
                    phase = "activation" if direction == "forward" else "compensation"
                    index = len(recommendation.transition)
                elif (recommendation.transition[index].action == "add") == (direction == "forward"):
                    phase = "startup"
                else:
                    phase = ("shutdown" if phase_key(direction, index, "shutdown") in record.deadlines
                             else "drain")
                phase_context = (direction, index, phase, None)
            if phase_context:
                direction, index, phase, _ = phase_context
                retry_limit = record.deadlines.get(phase_key(direction, index, phase))
                recovering = record.mutated is None or (retry_limit is not None and self.clock() > retry_limit)
                if recovering or retry_limit is None:
                    recovery_limit = self.clock() + min(self.ttl_s, self.drain_timeout_s)
                    retry_limit = min(recovery_limit, self.clock() + min(self.ttl_s, self.shutdown_timeout_s))
            if self.active.get(group) not in (None, key):
                return reject("unfinished resource-group operation")
            try:
                state = await self._observe(runtime, record, retry_limit)
            except (ValueError, TimeoutError) as error:
                if isinstance(error, TimeoutError):
                    self._emit("placement_timeout", key, name, phase="observation", reason=str(error))
                if record and not record.result:
                    self._emit("placement_degraded", key, name, reason=str(error), failed_compensation=["observation"])
                    return Result("degraded", None, None, str(error), ("observation",), record.last_verified)
                return reject(str(error))
            if recovering and phase_context:
                direction, index, phase, action = phase_context
                if record.deadlines.get(phase_key(direction, index, phase), float("inf")) < self.clock():
                    if record.direction == "forward":
                        record.reason = "phase deadline exceeded"
                        record.direction = "rollback"
                        record.rollback_index = min(record.index, len(recommendation.transition) - 1)
                        self._emit("placement_timeout", key, name, phase=phase, reason=record.reason)
                        self._emit("placement_rollback", key, name, reason=record.reason)
                    else:
                        renew_compensation = True
                    if record.mutated is False and action not in (None, "wait"):
                        record.mutated = None
            if record and record.result:
                try:
                    self._safe(state, state.workers, recommendation.profile["memory_reserve"])
                    if ((state.placement, state.workers) != (record.result.placement, record.result.workers)
                            or any(state.evidence[id].generation != gen for id, gen in record.generations.items())):
                        raise ValueError("superseded recommendation")
                    if record.result.status == "succeeded":
                        self._target_ready(state, recommendation.candidate)
                    elif record.result.status in {"rolled_back", "failed"}:
                        self._target_ready(state, record.origin)
                except ValueError as error:
                    return reject(str(error), state)
                record.result = replace(record.result, last_verified=state)
                return record.result
            original = record.original if record else frozenset(w.id for w in self.configs[name].workers)
            try:
                self._transition(recommendation, state)
                if not record:
                    if state.placement != name or state.workers != original:
                        raise ValueError("unexpected current placement or membership")
                    self._safe(state, state.workers, recommendation.profile["memory_reserve"])
                elif state.placement not in (name, recommendation.candidate):
                    raise ValueError("runtime placement mismatch")
            except ValueError as error:
                if record:
                    record.reason = str(error)
                    if record.direction != "rollback":
                        record.rollback_index = min(record.index, len(recommendation.transition) - 1)
                        record.direction = "rollback"
                else:
                    return reject(str(error), state)
            if not record:
                record = Operation(name, original, {id: ev.generation for id, ev in state.evidence.items()}, last_verified=state)
                self.journal[key] = record
                self.active[group] = key
            else:
                self._emit("placement_reconcile", key, name, phase=record.direction)
            reserve = recommendation.profile["memory_reserve"]
            steps = recommendation.transition
            def recovery_deadline():
                nonlocal recovery_limit
                if recovery_limit is None:
                    recovery_limit = self.clock() + min(self.ttl_s, self.drain_timeout_s)
                return recovery_limit
            async def observe(limit=None):
                if recovery_limit is not None:
                    limit = min(limit, recovery_limit) if limit is not None else recovery_limit
                snapshot = await self._observe(runtime, record, limit)
                if record.intent and record.intent[3] != "wait":
                    direction, index, _, action = record.intent
                    worker = (steps[index].worker if action != "activate" else
                              recommendation.candidate if direction == "forward" else name)
                    evidence = snapshot.evidence[worker] if action != "activate" else None
                    if record.mutated is not True:
                        generation = record.generations.get(worker)
                        if action == "start":
                            committed = (worker in snapshot.workers and evidence.state in {"starting", "running"}
                                         and evidence.generation == generation + 1)
                            unchanged = worker not in snapshot.workers and evidence.state == "stopped"
                        elif action == "stop":
                            committed = worker not in snapshot.workers and evidence.state == "stopped"
                            unchanged = worker in snapshot.workers and evidence.state in {"starting", "running"}
                        elif action in {"route", "unroute"}:
                            committed = worker in snapshot.workers and evidence.routing == (action == "route")
                            unchanged = worker in snapshot.workers and evidence.routing != (action == "route")
                        else:
                            committed = snapshot.placement == worker
                            unchanged = snapshot.placement == (name if direction == "forward" else recommendation.candidate)
                        if not committed and not unchanged:
                            raise ValueError("command outcome unconfirmed")
                        record.mutated = committed
                    if (action == "start" and worker in snapshot.workers
                            and evidence.state in {"starting", "running"}
                            and evidence.generation == record.generations[worker] + 1):
                        record.generations[worker] = evidence.generation
                if (any(snapshot.evidence[id].generation != gen for id, gen in record.generations.items())
                        and not (not retrying and record.mutated is False and record.intent and
                                 snapshot.placement == name and snapshot.workers == original)):
                    raise ValueError("worker generation changed")
                self._safe(snapshot, snapshot.workers, reserve)
                return snapshot
            def deadline(index, phase):
                return record.deadlines.setdefault(phase_key(record.direction, index, phase), self.clock() +
                                                   (self.startup_timeout_s if phase == "startup" else
                                                    self.drain_timeout_s if phase == "drain" else self.shutdown_timeout_s))
            async def command(action, worker, snapshot, index, phase):
                limit = deadline(index, phase)
                record.intent = (record.direction, index, phase, action)
                if action == "activate":
                    record.activation_pending = True
                self._emit("placement_" + action, key, name, worker)
                try:
                    await self._bounded(runtime.command(action, worker, snapshot, reserve=reserve,
                                                        models=self.models, deadline=limit), limit)
                except (ValueError, TimeoutError):
                    if record.mutated is False:
                        record.mutated = None
                    recovery_deadline()
                    try:
                        await observe()
                    except (ValueError, TimeoutError):
                        pass
                    raise
                record.mutated = True
                await observe(limit)
                record.intent = None
            async def drive(step, index, action):
                worker = step.worker
                phase = "startup" if action == "add" else "drain"
                deadline(index, phase)
                while True:
                    if phase == "drain" and phase_key(record.direction, index, "shutdown") in record.deadlines:
                        phase = "shutdown"
                    snapshot = await observe(deadline(index, phase))
                    before = frozenset(step.available_before if record.direction == "forward" else step.available_after)
                    after = frozenset(step.available_after if record.direction == "forward" else step.available_before)
                    if snapshot.workers not in (before, after):
                        raise ValueError("runtime membership mismatch")
                    ev = snapshot.evidence[worker]
                    if action == "add":
                        if worker in snapshot.workers and ev.state == "running" and ev.ready and ev.routing:
                            if phase_key(record.direction, index, "startup") in record.deadlines and self.clock() > deadline(index, "startup"):
                                raise TimeoutError("startup deadline exceeded")
                            return
                        if ev.state == "stopped":
                            self._safe(snapshot, snapshot.workers | {worker}, reserve)
                            await command("start", worker, snapshot, index, "startup")
                        elif ev.state == "running" and ev.ready and not ev.routing:
                            await command("route", worker, snapshot, index, "startup")
                        else:
                            limit = deadline(index, "startup")
                            record.intent = (record.direction, index, "startup", "wait")
                            await self._bounded(asyncio.sleep(.01), limit)
                    else:
                        if worker not in snapshot.workers and ev.state == "stopped":
                            if phase_key(record.direction, index, "shutdown") in record.deadlines and self.clock() > deadline(index, "shutdown"):
                                raise TimeoutError("shutdown deadline exceeded")
                            return
                        if ev.routing:
                            await command("unroute", worker, snapshot, index, "drain")
                        elif ev.inflight:
                            limit = deadline(index, "drain")
                            record.intent = (record.direction, index, "drain", "wait")
                            await self._bounded(asyncio.sleep(.01), limit)
                        else:
                            if (phase_key(record.direction, index, "drain") in record.deadlines
                                    and phase_key(record.direction, index, "shutdown") not in record.deadlines
                                    and self.clock() > deadline(index, "drain")):
                                raise TimeoutError("drain deadline exceeded")
                            self._safe(snapshot, snapshot.workers - {worker}, reserve)
                            await command("stop", worker, snapshot, index, "shutdown")
            async def terminal(status, reason="", failed=(), limit=None):
                if recovery_limit is not None:
                    limit = min(limit, recovery_limit) if limit is not None else recovery_limit
                try:
                    snapshot = await self._observe(runtime, record, limit)
                except TimeoutError as error:
                    intent = record.intent
                    worker = steps[intent[1]].worker if intent and intent[1] < len(steps) else None
                    self._emit("placement_timeout", key, name, worker,
                               phase=intent[2] if intent else "terminal_verification", reason=str(error))
                    snapshot = None
                except ValueError:
                    snapshot = None
                if snapshot is None:
                    self._emit("placement_degraded", key, name, reason=reason or "state unverified",
                               failed_compensation=list(failed) or ["verification"])
                    return Result("degraded", None, None, reason or "state unverified", tuple(failed) or ("verification",), record.last_verified)
                if status != "degraded":
                    try:
                        self._safe(snapshot, snapshot.workers, reserve)
                        if status in {"succeeded", "rolled_back"} and any(snapshot.evidence[id].generation != gen for id, gen in record.generations.items()):
                            raise ValueError("worker generation changed")
                    except ValueError as error:
                        status, reason = "degraded", str(error)
                if status == "succeeded":
                    target = frozenset(w.id for w in self.configs[recommendation.candidate].workers)
                    try:
                        if snapshot.placement != recommendation.candidate or snapshot.workers != target:
                            raise ValueError("target placement unconfirmed")
                        self._target_ready(snapshot, recommendation.candidate)
                    except ValueError as error:
                        status, reason = "degraded", str(error)
                elif status in {"rolled_back", "failed"}:
                    if snapshot.placement != name or snapshot.workers != original:
                        status, reason = "degraded", "original placement unconfirmed"
                    else:
                        try:
                            self._target_ready(snapshot, name)
                        except ValueError as error:
                            status, reason = "degraded", str(error)
                result = Result(status, snapshot.placement, snapshot.workers, reason, tuple(failed), snapshot)
                if status != "degraded":
                    record.intent = None
                    record.activation_pending = False
                    record.result = result
                    self.active.pop(group, None)
                self._emit("placement_" + status, key, name, reason=reason, workers=sorted(snapshot.workers),
                           failed_compensation=list(failed))
                return result
            try:
                if record.direction == "forward":
                    for index in range(record.index, len(steps)):
                        step = steps[index]
                        await drive(step, index, step.action)
                        record.index = index + 1
                        record.intent = None
                        self._emit("placement_step_completed", key, name, step.worker, action=step.action)
                    activation_limit = deadline(len(steps), "activation")
                    snapshot = await observe(activation_limit)
                    if record.activation_pending and snapshot.placement == recommendation.candidate:
                        # The adapter committed before cancellation interrupted its acknowledgement.
                        # Verify under the original deadline without repeating the mutation.
                        record.mutated = True
                        record.intent = None
                    else:
                        await command("activate", recommendation.candidate, snapshot, len(steps), "activation")
                    outcome = await terminal("succeeded", limit=deadline(len(steps), "activation"))
                    if outcome.status == "degraded" and outcome.workers is not None:
                        raise ValueError(outcome.reason)
                    return outcome
                raise ValueError(record.reason or "compensation pending")
            except (ValueError, TimeoutError) as error:
                recovery_deadline()
                if isinstance(error, TimeoutError) and record.direction == "forward":
                    index = record.intent[1] if record.intent else record.index
                    self._emit("placement_timeout", key, name,
                               steps[index].worker if index < len(steps) else None,
                               phase=record.intent[2] if record.intent else "observation", reason=str(error))
                recovered = None
                if (record.intent and record.intent[3] != "wait") or renew_compensation:
                    try:
                        recovered = await observe()
                    except (ValueError, TimeoutError):
                        if record.direction != "rollback":
                            record.reason = str(error)
                            record.rollback_index = min(record.index, len(steps) - 1)
                            record.direction = "rollback"
                            self._emit("placement_rollback", key, name, reason=record.reason)
                        return await terminal("degraded", record.reason or str(error), ("verification",))
                if record.mutated is False:
                    try:
                        unchanged = recovered or await observe()
                        if (unchanged.placement == name and unchanged.workers == original and
                                all(unchanged.evidence[id].ready and unchanged.evidence[id].routing for id in original)):
                            return await terminal("failed", str(error))
                    except (ValueError, TimeoutError):
                        pass
                if record.direction != "rollback":
                    record.reason = str(error)
                    record.direction = "rollback"
                    record.rollback_index = min(record.index, len(steps) - 1)
                    record.intent = None
                    self._emit("placement_rollback", key, name, reason=record.reason)
                if renew_compensation:
                    record.rollback_attempt += 1
                failed = []
                try:
                    for index in range(record.rollback_index, -1, -1):
                        step = steps[index]
                        await drive(step, index, "remove" if step.action == "add" else "add")
                        record.rollback_index = index - 1
                        record.intent = None
                        self._emit("placement_rollback_step", key, name, step.worker)
                    snapshot = await observe(deadline(len(steps), "compensation") if record.activation_pending else None)
                    if snapshot.placement != name:
                        if not record.activation_pending or snapshot.placement != recommendation.candidate:
                            raise ValueError("runtime placement mismatch")
                        if snapshot.workers != original or any(not snapshot.evidence[id].ready or
                                not snapshot.evidence[id].routing for id in original):
                            raise ValueError("original placement not ready for activation")
                        await command("activate", name, snapshot, len(steps), "compensation")
                    return await terminal("degraded" if record.mutated is None else
                                          "rolled_back" if record.mutated else "failed", record.reason,
                                          limit=deadline(len(steps), "compensation") if record.activation_pending else None)
                except (ValueError, TimeoutError) as failure:
                    failed.append(steps[max(record.rollback_index, 0)].worker if record.rollback_index >= 0 else "verification")
                    self._emit("placement_timeout" if isinstance(failure, TimeoutError) else "placement_compensation_failed",
                               key, name, failed[0], reason=str(failure))
                    return await terminal("degraded", record.reason or str(failure), failed)
        finally:
            for lock in reversed(acquired):
                lock.release()
