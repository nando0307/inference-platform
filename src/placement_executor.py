"""In-memory simulated placement executor. Never starts serving workers."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from threading import RLock
from time import monotonic, sleep

from .placement_planner import Recommendation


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
    simulated: bool = True


@dataclass(frozen=True)
class Result:
    status: str
    placement: str
    workers: frozenset[str]
    reason: str = ""
    failed_compensation: tuple[str, ...] = ()


@dataclass
class Operation:
    completed: list = field(default_factory=list)
    phase: str = "pending"
    generations: dict[str, int] = field(default_factory=dict)
    result: Result | None = None


class PlacementExecutor:
    """Process-local simulated state and journal; no crash-durability guarantee."""

    def __init__(self, configs, *, ttl_s=30, drain_timeout_s=10,
                 startup_timeout_s=30, shutdown_timeout_s=10, clock=monotonic):
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
               for v in (ttl_s, drain_timeout_s, startup_timeout_s, shutdown_timeout_s)):
            raise ValueError("executor deadlines must be finite and positive")
        self.configs, self.ttl_s = configs, ttl_s
        self.drain_timeout_s, self.startup_timeout_s, self.shutdown_timeout_s = (drain_timeout_s, startup_timeout_s, shutdown_timeout_s)
        self.clock, self.journal, self.events = clock, {}, []
        self.members = {}
        self.eligible = {}
        self.locks = {name: RLock() for name in configs}
        self.phase = {}

    def execute(self, recommendation: Recommendation, observe):
        key = sha256(json.dumps(recommendation.to_dict(), sort_keys=True).encode()).hexdigest()
        name = recommendation.current
        if name not in self.locks:
            return Result("rejected", name, frozenset(), "unknown placement")
        with self.locks[name]:
            record = self.journal.get(key)
            if record and record.result:
                return record.result
            workers = {w.id: w for c in self.configs.values() for w in c.workers}
            models = {m.id for m in self.configs[name].models.values()}
            current = self.members.get(name)
            def emit(event, worker=None, **fields):
                self.events.append({"event": event, "placement": name, "worker": worker,
                                    "recommendation": key, "simulated": True, **fields})
            def finish(status, reason="", failed=()):
                result = Result(status, name if status != "succeeded" else recommendation.candidate,
                                frozenset(self.members.get(name, ())), reason, tuple(failed))
                record.result = result
                emit("placement_" + status, reason=reason, workers=sorted(result.workers), failed_compensation=list(failed))
                return result
            def read():
                state = observe()
                now = self.clock()
                if (not isinstance(state, RuntimeSnapshot) or not state.simulated
                        or not isinstance(state.observed_at, (int, float)) or not math.isfinite(state.observed_at)
                        or not 0 <= now - state.observed_at <= self.ttl_s
                        or set(state.memory) != set(workers) or set(state.evidence) != set(workers)):
                    raise ValueError("unknown or stale resource/worker evidence")
                for id, value in state.memory.items():
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("invalid resource evidence")
                for id, ev in state.evidence.items():
                    if (type(ev.generation) is not int or ev.generation < 0 or ev.state not in {"running", "stopped"}
                            or type(ev.ready) is not bool or type(ev.routing) is not bool
                            or type(ev.inflight) is not int or ev.inflight < 0
                            or not isinstance(ev.observed_at, (int, float)) or not math.isfinite(ev.observed_at)
                            or not 0 <= now - ev.observed_at <= self.ttl_s):
                        raise ValueError("unknown or stale worker evidence")
                return state
            def safe(state, members, eligible, generations):
                if any(state.evidence[id].generation != gen for id, gen in generations.items()):
                    raise ValueError("worker generation changed")
                if any(sum(state.memory[id] for id in members if workers[id].gpu_uuid == gpu) > .8
                       for gpu in {w.gpu_uuid for w in workers.values()}):
                    raise ValueError("resource limit")
                if any(not any(workers[id].model == model and id in eligible
                               and state.evidence[id].state == "running" and state.evidence[id].ready
                               and state.evidence[id].routing for id in members) for model in models):
                    raise ValueError("required model unavailable")
            def wait(worker, phase, timeout, predicate):
                self.phase[worker] = phase
                emit("placement_" + phase, worker)
                deadline = self.clock() + timeout
                while True:
                    state = read()
                    safe(state, self.members[name], eligible, generations)
                    if predicate(state.evidence[worker]):
                        return state
                    if self.clock() >= deadline:
                        emit("placement_timeout", worker, phase=phase)
                        raise TimeoutError(phase + " deadline exceeded")
                    sleep(.01)
            try:
                state = read()
            except ValueError as error:
                emit("placement_rejected", reason=str(error))
                return Result("rejected", name, frozenset(current or ()), str(error))
            if state.placement != name:
                emit("placement_rejected", reason="runtime placement mismatch")
                return Result("rejected", name, frozenset(current or ()), "runtime placement mismatch")
            if current is None:
                current = set(state.workers)
                self.members[name] = current
            elif set(state.workers) != current:
                emit("placement_rejected", reason="runtime membership mismatch")
                return Result("rejected", name, frozenset(current), "runtime membership mismatch")
            generations = record.generations if record else {id: ev.generation for id, ev in state.evidence.items()}
            eligible = self.eligible.setdefault(name, set(current))
            try:
                if (recommendation.schema_version != 1 or recommendation.action != "recommend"
                        or recommendation.candidate == name or recommendation.candidate not in self.configs
                        or any(label != cfg.placement for label, cfg in self.configs.items())
                        or not recommendation.transition):
                    raise ValueError("unsupported recommendation or current placement")
                proposed = {w.id for w in self.configs[name].workers}
                target = {w.id for w in self.configs[recommendation.candidate].workers}
                for step in recommendation.transition:
                    if (step.action not in {"add", "remove"} or step.worker not in workers
                            or tuple(sorted(proposed)) != step.available_before
                            or (step.action == "add" and (step.worker in proposed or step.worker not in target))
                            or (step.action == "remove" and (step.worker not in proposed or step.worker in target))):
                        raise ValueError("malformed transition")
                    proposed = proposed | {step.worker} if step.action == "add" else proposed - {step.worker}
                    if tuple(sorted(proposed)) != step.available_after:
                        raise ValueError("malformed transition")
                if proposed != target:
                    raise ValueError("transition target mismatch")
                expected = set(recommendation.transition[len(record.completed) - 1].available_after) if record and record.completed else {w.id for w in self.configs[name].workers}
                if record and record.phase in {"add", "remove"} and len(record.completed) < len(recommendation.transition):
                    interrupted = recommendation.transition[len(record.completed)]
                    if current == set(interrupted.available_after):
                        record.completed.append(interrupted)
                        expected = set(interrupted.available_after)
                if current != expected:
                    raise ValueError("interrupted membership mismatch")
                safe(state, current, eligible, generations)
            except ValueError as error:
                emit("placement_rejected", reason=str(error), workers=sorted(current))
                return Result("rejected", name, frozenset(current), str(error))
            if record is None:
                record = Operation(generations=generations)
                self.journal[key] = record
            else:
                emit("placement_reconcile", workers=sorted(current), phase=record.phase)
            try:
                for step in recommendation.transition[len(record.completed):]:
                    state = read()
                    safe(state, current, eligible, generations)
                    if tuple(sorted(current)) != step.available_before:
                        raise ValueError("interrupted membership mismatch")
                    worker = step.worker
                    record.phase = step.action
                    if step.action == "add":
                        candidate = current | {worker}
                        safe(state, candidate, eligible, generations)
                        wait(worker, "starting", self.startup_timeout_s,
                             lambda ev: ev.state == "running" and ev.ready and ev.routing)
                        current.add(worker)
                        eligible.add(worker)
                    else:
                        eligible.discard(worker)
                        emit("placement_draining", worker)
                        wait(worker, "draining", self.drain_timeout_s,
                             lambda ev: not ev.routing and ev.inflight == 0)
                        state = read()
                        safe(state, current - {worker}, eligible, generations)
                        wait(worker, "stopping", self.shutdown_timeout_s, lambda ev: ev.state == "stopped")
                        current.remove(worker)
                    record.completed.append(step)
                    record.phase = "pending"
                    emit("placement_step_completed", worker, action=step.action, workers=sorted(current))
                state = read()
                safe(state, current, eligible, generations)
                return finish("succeeded")
            except (ValueError, TimeoutError) as error:
                emit("placement_rollback", reason=str(error), workers=sorted(current))
                failed = []
                for id in current - eligible:
                    try:
                        wait(id, "restarting", self.startup_timeout_s,
                             lambda ev: ev.state == "running" and ev.ready and ev.routing)
                        eligible.add(id)
                    except (ValueError, TimeoutError):
                        failed.append(id)
                for step in reversed(record.completed):
                    if failed:
                        break
                    try:
                        state = read()
                        safe(state, current, eligible, generations)
                        worker = step.worker
                        if step.action == "add":
                            safe(state, current - {worker}, eligible - {worker}, generations)
                            eligible.remove(worker)
                            current.remove(worker)
                        else:
                            safe(state, current | {worker}, eligible, generations)
                            wait(worker, "restarting", self.startup_timeout_s,
                                 lambda ev: ev.state == "running" and ev.ready and ev.routing)
                            current.add(worker)
                            eligible.add(worker)
                        emit("placement_rollback_step", worker)
                    except (ValueError, TimeoutError):
                        failed.append(step.worker)
                        break
                if not failed and current == {w.id for w in self.configs[name].workers}:
                    try:
                        state = read()
                        self.eligible[name] = {id for id in current if state.evidence[id].routing}
                        safe(state, current, self.eligible[name], generations)
                        return finish("rolled_back", str(error))
                    except ValueError:
                        pass
                return finish("degraded", str(error), failed or [step.worker for step in record.completed])
