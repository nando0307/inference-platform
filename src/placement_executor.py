"""In-memory simulated placement executor. Never starts serving workers."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from queue import Empty, Queue
from threading import RLock, Thread
from time import monotonic, sleep

from .placement_planner import History, Recommendation, Step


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
    memory_at: float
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
    waiting: tuple[str, str] | None = None
    deadline: float | None = None
    real_deadline: float | None = None
    reason: str = ""
    snapshot: RuntimeSnapshot | None = None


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
        lock = RLock()
        self.locks = {name: lock for name in configs}
        self.phase = {}

    def execute(self, recommendation: Recommendation, observe):
        if (not isinstance(recommendation, Recommendation)
                or type(recommendation.current) is not str or type(recommendation.candidate) is not str
                or type(recommendation.schema_version) is not int or recommendation.schema_version != 1
                or type(recommendation.at_s) not in (int, float) or not math.isfinite(recommendation.at_s) or recommendation.at_s < 0
                or type(recommendation.action) is not str or type(recommendation.reason) is not str
                or not isinstance(recommendation.history, History)
                or not isinstance(recommendation.profile, dict)
                or type(recommendation.transition) is not tuple
                or any(not isinstance(step, Step) or type(step.action) is not str or type(step.worker) is not str
                       or type(step.available_before) is not tuple or type(step.available_after) is not tuple
                       or any(type(id) is not str for id in (*step.available_before, *step.available_after))
                       for step in recommendation.transition)):
            return Result("rejected", "", frozenset(), "unsupported recommendation")
        try:
            key = sha256(json.dumps(recommendation.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()
        except (TypeError, ValueError, OverflowError):
            return Result("rejected", recommendation.current, frozenset(), "malformed recommendation")
        name = recommendation.current
        if name not in self.locks:
            return Result("rejected", name, frozenset(), "unknown placement")
        with self.locks[name]:
            record = self.journal.get(key)
            workers = {w.id: w for c in self.configs.values() for w in c.workers}
            models = {m.id for m in self.configs[name].models.values()}
            current = self.members.get(name)
            last_state = None
            def emit(event, worker=None, **fields):
                self.events.append({"event": event, "placement": name, "worker": worker,
                                    "recommendation": key, "simulated": True, **fields})
            def finish(status, reason="", failed=()):
                verified = last_state or record.snapshot
                result = Result(status, verified.placement if verified else name,
                                verified.workers if verified else frozenset(self.members.get(name, ())), reason, tuple(failed))
                if status == "succeeded":
                    self.members[recommendation.candidate] = self.members.pop(name)
                    self.eligible[recommendation.candidate] = self.eligible.pop(name)
                record.result = result
                emit("placement_" + status, reason=reason, workers=sorted(result.workers), failed_compensation=list(failed))
                return result
            def call(fn, limit):
                if limit <= 0:
                    if record and record.waiting:
                        emit("placement_timeout", record.waiting[0], phase=record.waiting[1])
                    raise TimeoutError("phase deadline exceeded")
                response = Queue(maxsize=1)
                def sample():
                    try:
                        response.put((True, fn()))
                    except BaseException as error:
                        response.put((False, error))
                Thread(target=sample, daemon=True).start()
                try:
                    ok, value = response.get(timeout=limit)
                except Empty:
                    if record and record.waiting:
                        emit("placement_timeout", record.waiting[0], phase=record.waiting[1])
                    raise TimeoutError("observation deadline exceeded") from None
                if not ok:
                    raise value
                return value
            def read(check_membership=True, phase_bound=True):
                nonlocal last_state
                limit = self.ttl_s
                if phase_bound and record and record.waiting:
                    limit = min(limit, record.deadline - self.clock(), record.real_deadline - monotonic())
                if limit <= 0:
                    if record and record.waiting:
                        emit("placement_timeout", record.waiting[0], phase=record.waiting[1])
                    raise TimeoutError("phase deadline exceeded")
                state = call(observe, limit)
                now = self.clock()
                if (not isinstance(state, RuntimeSnapshot) or state.simulated is not True
                        or type(state.placement) is not str or type(state.workers) is not frozenset
                        or any(type(id) is not str for id in state.workers)
                        or type(state.memory) is not dict or type(state.evidence) is not dict
                        or type(state.observed_at) not in (int, float) or not math.isfinite(state.observed_at)
                        or not 0 <= now - state.observed_at <= self.ttl_s
                        or type(state.memory_at) not in (int, float) or not math.isfinite(state.memory_at)
                        or not 0 <= now - state.memory_at <= self.ttl_s
                        or set(state.memory) != set(workers) or set(state.evidence) != set(workers)):
                    raise ValueError("unknown or stale resource/worker evidence")
                for id, value in state.memory.items():
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("invalid resource evidence")
                for id, ev in state.evidence.items():
                    if (not isinstance(ev, WorkerEvidence)
                            or type(ev.generation) is not int or ev.generation < 0 or type(ev.state) is not str
                            or ev.state not in {"running", "stopped"}
                            or type(ev.ready) is not bool or type(ev.routing) is not bool
                            or type(ev.inflight) is not int or ev.inflight < 0
                            or type(ev.observed_at) not in (int, float) or not math.isfinite(ev.observed_at)
                            or not 0 <= now - ev.observed_at <= self.ttl_s):
                        raise ValueError("unknown or stale worker evidence")
                if not set(state.workers) <= set(workers):
                    raise ValueError("unknown worker membership")
                last_state = state
                if record:
                    record.snapshot = state
                if check_membership and (state.placement != name or (name in self.members and set(state.workers) != self.members[name])):
                    pending = record.waiting if record else None
                    worker = pending[0] if pending else None
                    starting = (pending and pending[1] in {"starting", "restarting"}
                                and worker not in self.members.get(name, ())
                                and set(state.workers) == self.members.get(name, set()) | {worker}
                                and state.evidence[worker].state == "running" and state.evidence[worker].ready
                                and state.evidence[worker].routing)
                    stopping = (pending and pending[1] == "stopping"
                                and worker in self.members.get(name, ())
                                and set(state.workers) == self.members[name] - {worker}
                                and state.evidence[worker].state == "stopped")
                    if state.placement != name or not (starting or stopping):
                        raise ValueError("runtime membership mismatch")
                return state
            def safe(state, members, eligible, generations):
                if any(state.evidence[id].generation != gen for id, gen in generations.items()):
                    raise ValueError("worker generation changed")
                if any(sum(state.memory[id] for id in members if workers[id].gpu_uuid == gpu) > 1 - recommendation.profile["memory_reserve"] + 1e-9
                       for gpu in {w.gpu_uuid for w in workers.values()}):
                    raise ValueError("resource limit")
                if any(not any(workers[id].model == model and id in eligible
                               and state.evidence[id].state == "running" and state.evidence[id].ready
                               and state.evidence[id].routing for id in members) for model in models):
                    raise ValueError("required model unavailable")
            def wait(worker, phase, timeout, predicate, proposed=None):
                if record.waiting != (worker, phase):
                    record.waiting = (worker, phase)
                    record.deadline = self.clock() + timeout
                    record.real_deadline = monotonic() + timeout
                self.phase[worker] = phase
                emit("placement_" + phase, worker)
                while True:
                    state = read()
                    safe(state, proposed if proposed is not None else self.members[name], eligible, generations)
                    if self.clock() > record.deadline or monotonic() > record.real_deadline:
                        emit("placement_timeout", worker, phase=phase)
                        raise TimeoutError(phase + " deadline exceeded")
                    if predicate(state.evidence[worker]):
                        return state
                    sleep(.01)
            try:
                state = read(check_membership=False)
            except (ValueError, TimeoutError) as error:
                if record and not record.result:
                    record.reason = str(error)
                    record.phase = "rollback"
                    emit("placement_rollback", reason=record.reason)
                    return finish("degraded", record.reason, [record.waiting[0] if record.waiting else "observation"])
                emit("placement_rejected", reason=str(error))
                return Result("rejected", name, frozenset(current or ()), str(error))
            if record and record.result:
                if (state.placement == record.result.placement and state.workers == record.result.workers
                        and self.members.get(state.placement) == set(state.workers)):
                    return record.result
                emit("placement_rejected", reason="superseded recommendation", workers=sorted(state.workers))
                return Result("rejected", name, state.workers, "superseded recommendation")
            if state.placement != name:
                if (record and record.phase == "activation" and state.placement == recommendation.candidate
                        and state.workers == frozenset(w.id for w in self.configs[recommendation.candidate].workers)
                        and self.clock() <= record.deadline and monotonic() <= record.real_deadline):
                    current = self.members[name]
                    try:
                        safe(state, current, self.eligible[name], record.generations)
                        if any(not (state.evidence[id].ready and state.evidence[id].routing) for id in current):
                            raise ValueError("target worker unavailable")
                    except ValueError as error:
                        return finish("degraded", str(error), ["activation"])
                    return finish("succeeded")
                if record and not record.result:
                    return finish("degraded", "runtime placement mismatch", ["activation"])
                emit("placement_rejected", reason="runtime placement mismatch", workers=sorted(state.workers))
                return Result("rejected", name, state.workers, "runtime placement mismatch")
            if current is not None and current != set(state.workers):
                if (record and record.phase == "add"
                        and len(record.completed) < len(recommendation.transition)):
                    interrupted = recommendation.transition[len(record.completed)]
                    worker = interrupted.worker
                    ev = state.evidence.get(worker)
                    if (interrupted.action == "add" and current == set(interrupted.available_before)
                            and set(state.workers) == set(interrupted.available_after)
                            and ev and ev.state == "running" and ev.ready and ev.routing
                            and record.waiting == (worker, "starting")
                            and self.clock() <= record.deadline and monotonic() <= record.real_deadline):
                        try:
                            safe(state, set(state.workers), self.eligible[name] | {worker}, record.generations)
                        except ValueError:
                            pass
                        else:
                            current.update(state.workers)
                            self.eligible[name].add(worker)
                            record.completed.append(interrupted)
                            record.waiting = None
                            record.deadline = record.real_deadline = None
                            record.phase = "pending"
                if (record and current != set(state.workers) and record.phase == "remove"
                        and len(record.completed) < len(recommendation.transition)):
                    interrupted = recommendation.transition[len(record.completed)]
                    if (interrupted.action == "remove" and record.waiting == (interrupted.worker, "stopping")
                            and current == set(interrupted.available_before)
                            and set(state.workers) == set(interrupted.available_after)
                            and state.evidence[interrupted.worker].state == "stopped"
                            and self.clock() <= record.deadline and monotonic() <= record.real_deadline):
                        current.intersection_update(state.workers)
                        record.completed.append(interrupted)
                        record.waiting = None
                        record.deadline = record.real_deadline = None
                        record.phase = "pending"
                if (record and record.phase == "rollback" and record.completed
                        and current != set(state.workers)
                        and set(state.workers) == set(record.completed[-1].available_before)
                        and record.waiting == (record.completed[-1].worker,
                                              "stopping" if record.completed[-1].action == "add" else "restarting")
                        and self.clock() <= record.deadline and monotonic() <= record.real_deadline):
                    step = record.completed[-1]
                    ev = state.evidence[step.worker]
                    if ((step.action == "add" and ev.state == "stopped")
                            or (step.action == "remove" and ev.state == "running" and ev.ready and ev.routing)):
                        try:
                            safe(state, set(state.workers), self.eligible[name] | ({step.worker} if step.action == "remove" else set()), record.generations)
                        except ValueError:
                            pass
                        else:
                            current.clear()
                            current.update(state.workers)
                            if step.action == "remove":
                                self.eligible[name].add(step.worker)
                            record.completed.pop()
                            record.waiting = None
                            record.deadline = record.real_deadline = None
                if current != set(state.workers) and record:
                    current.update(state.workers)
                    self.eligible[name].intersection_update(current)
                    record.phase = "rollback"
                    record.reason = "runtime membership mismatch"
                    emit("placement_rollback", reason=record.reason, workers=sorted(current))
                    return finish("degraded", "runtime membership mismatch", ["runtime membership mismatch"])
                if current != set(state.workers):
                    emit("placement_rejected", reason="runtime membership mismatch", workers=sorted(state.workers))
                    return Result("rejected", name, state.workers, "runtime membership mismatch")
            current = current if current is not None else set(state.workers)
            generations = record.generations if record else {id: ev.generation for id, ev in state.evidence.items()}
            eligible = self.eligible.get(name, set(current))
            preflight_error = None
            try:
                if (recommendation.schema_version != 1 or recommendation.action != "recommend"
                        or recommendation.candidate == name or recommendation.candidate not in self.configs
                        or any(label != cfg.placement for label, cfg in self.configs.items())
                        or not recommendation.transition):
                    raise ValueError("unsupported recommendation or current placement")
                proposed = {w.id for w in self.configs[name].workers}
                target = {w.id for w in self.configs[recommendation.candidate].workers}
                pending, removals = target - proposed, proposed - target
                if (not isinstance(recommendation.profile, dict)
                        or type(recommendation.profile.get("memory_reserve")) not in (int, float)
                        or not math.isfinite(recommendation.profile["memory_reserve"])
                        or not 0 <= recommendation.profile["memory_reserve"] < 1
                        or type(recommendation.profile.get("transition_step_s")) not in (int, float)
                        or not math.isfinite(recommendation.profile["transition_step_s"])
                        or recommendation.profile["transition_step_s"] <= 0):
                    raise ValueError("malformed recommendation profile")
                reserve = recommendation.profile["memory_reserve"]
                def valid(members):
                    return (models <= {workers[id].model for id in members}
                            and all(sum(state.memory[id] for id in members if workers[id].gpu_uuid == gpu) <= 1 - reserve + 1e-9
                                    for gpu in {w.gpu_uuid for w in workers.values()}))
                for step in recommendation.transition:
                    options = [("add", id, proposed | {id}) for id in sorted(pending)] + [("remove", id, proposed - {id}) for id in sorted(removals)]
                    choice = next(((action, id, members) for action, id, members in options if valid(members)), None)
                    if (not isinstance(step, Step) or choice is None
                            or (step.action, step.worker) != choice[:2]
                            or type(step.impact_s) not in (int, float) or step.impact_s != recommendation.profile["transition_step_s"]
                            or tuple(sorted(proposed)) != step.available_before
                            or tuple(sorted(choice[2])) != step.available_after):
                        raise ValueError("malformed transition")
                    proposed = choice[2]
                    (pending if step.action == "add" else removals).remove(step.worker)
                if proposed != target:
                    raise ValueError("transition target mismatch")
                expected = set(recommendation.transition[len(record.completed) - 1].available_after) if record and record.completed else {w.id for w in self.configs[name].workers}
                if record and record.phase == "rollback" and record.completed and current == set(record.completed[-1].available_before):
                    record.completed.pop()
                    record.waiting = None
                    record.deadline = record.real_deadline = None
                    expected = set(recommendation.transition[len(record.completed) - 1].available_after) if record.completed else {w.id for w in self.configs[name].workers}
                if record and record.phase in {"add", "remove"} and len(record.completed) < len(recommendation.transition):
                    interrupted = recommendation.transition[len(record.completed)]
                    if current == set(interrupted.available_after):
                        record.completed.append(interrupted)
                        expected = set(interrupted.available_after)
                if current != expected:
                    raise ValueError("interrupted membership mismatch")
                safe(state, current, eligible, generations)
            except ValueError as error:
                if record is None:
                    emit("placement_rejected", reason=str(error), workers=sorted(current))
                    return Result("rejected", name, frozenset(current), str(error))
                preflight_error = error
            if record is None:
                self.members[name] = current
                self.eligible[name] = eligible
                record = Operation(generations=generations)
                self.journal[key] = record
            else:
                emit("placement_reconcile", workers=sorted(current), phase=record.phase)
            try:
                if preflight_error:
                    raise preflight_error
                if record.phase == "rollback":
                    raise ValueError(record.reason)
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
                             lambda ev: ev.state == "running" and ev.ready and ev.routing, candidate)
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
                    record.waiting = None
                    record.deadline = record.real_deadline = None
                    record.phase = "pending"
                    emit("placement_step_completed", worker, action=step.action, workers=sorted(current))
                state = read()
                safe(state, current, eligible, generations)
                if record.phase != "activation":
                    record.phase = "activation"
                    record.waiting = ("placement", "activating")
                    record.deadline = self.clock() + self.shutdown_timeout_s
                    record.real_deadline = monotonic() + self.shutdown_timeout_s
                activate = getattr(observe, "activate", None)
                if not callable(activate):
                    raise ValueError("simulated placement activation unavailable")
                call(lambda: activate(recommendation.candidate),
                     min(record.deadline - self.clock(), record.real_deadline - monotonic()))
                state = read(check_membership=False)
                if (self.clock() > record.deadline or monotonic() > record.real_deadline
                        or state.placement != recommendation.candidate
                        or state.workers != frozenset(current)):
                    raise ValueError("target placement unconfirmed")
                safe(state, current, eligible, generations)
                if any(not (state.evidence[id].ready and state.evidence[id].routing) for id in current):
                    raise ValueError("target worker unavailable")
                record.waiting = None
                record.deadline = record.real_deadline = None
                return finish("succeeded")
            except (ValueError, TimeoutError) as error:
                if (str(error) == "runtime membership mismatch" and last_state is not None
                        and last_state.placement == name and set(last_state.workers) != current):
                    current.clear()
                    current.update(last_state.workers)
                    eligible.intersection_update(current)
                    emit("placement_rollback", reason=str(error), workers=sorted(current))
                    return finish("degraded", str(error), ["runtime membership mismatch"])
                if record.phase != "rollback":
                    record.reason = str(error)
                    record.phase = "rollback"
                    record.waiting = None
                    record.deadline = record.real_deadline = None
                emit("placement_rollback", reason=record.reason, workers=sorted(current))
                if str(error) == "observation deadline exceeded":
                    return finish("degraded", record.reason, [record.waiting[0] if record.waiting else "observation"])
                failed = []
                for id in current - eligible:
                    if (record.completed and record.completed[-1].action == "add"
                            and id == record.completed[-1].worker and record.waiting
                            and record.waiting[1] in {"draining", "stopping"}):
                        continue
                    try:
                        wait(id, "restarting", self.startup_timeout_s,
                             lambda ev: ev.state == "running" and ev.ready and ev.routing)
                        eligible.add(id)
                    except (ValueError, TimeoutError) as failure:
                        failed.append(id)
                        if str(failure) == "runtime membership mismatch" and last_state and last_state.placement == name:
                            current.clear()
                            current.update(last_state.workers)
                            eligible.intersection_update(current)
                        break
                while record.completed and not failed:
                    step = record.completed[-1]
                    try:
                        state = read()
                        safe(state, current, eligible, generations)
                        worker = step.worker
                        if step.action == "add":
                            safe(state, current - {worker}, eligible - {worker}, generations)
                            eligible.discard(worker)
                            if record.waiting != (worker, "stopping"):
                                wait(worker, "draining", self.drain_timeout_s,
                                     lambda ev: not ev.routing and ev.inflight == 0)
                            state = read()
                            safe(state, current - {worker}, eligible, generations)
                            wait(worker, "stopping", self.shutdown_timeout_s, lambda ev: ev.state == "stopped")
                            current.remove(worker)
                        else:
                            candidate = current | {worker}
                            safe(state, candidate, eligible, generations)
                            wait(worker, "restarting", self.startup_timeout_s,
                                 lambda ev: ev.state == "running" and ev.ready and ev.routing, candidate)
                            current.add(worker)
                            eligible.add(worker)
                        record.completed.pop()
                        record.waiting = None
                        record.deadline = record.real_deadline = None
                        emit("placement_rollback_step", worker)
                    except (ValueError, TimeoutError) as failure:
                        failed.append(step.worker)
                        if str(failure) == "runtime membership mismatch" and last_state and last_state.placement == name:
                            current.clear()
                            current.update(last_state.workers)
                            eligible.intersection_update(current)
                if not failed and current == {w.id for w in self.configs[name].workers}:
                    try:
                        state = read()
                        eligible.intersection_update({id for id in current if state.evidence[id].routing})
                        safe(state, current, eligible, generations)
                        return finish("rolled_back", record.reason)
                    except (ValueError, TimeoutError):
                        failed.append("verification")
                return finish("degraded", record.reason, failed or [step.worker for step in record.completed] or ["verification"])
