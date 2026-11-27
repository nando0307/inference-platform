"""In-memory simulated placement executor. Never starts serving workers."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from time import monotonic

from .placement_planner import Recommendation


@dataclass(frozen=True)
class RuntimeSnapshot:
    placement: str
    workers: frozenset[str]
    ready: frozenset[str]
    memory: dict[str, float]
    observed_at: float
    simulated: bool = True


@dataclass(frozen=True)
class Result:
    status: str
    placement: str
    workers: frozenset[str]
    reason: str = ""


class PlacementExecutor:
    """A small, process-local journal; it makes no crash-durability claim."""

    def __init__(self, configs, *, ttl_s=30, drain_timeout_s=10,
                 startup_timeout_s=30, shutdown_timeout_s=10, clock=monotonic):
        for value in (ttl_s, drain_timeout_s, startup_timeout_s, shutdown_timeout_s):
            if value <= 0:
                raise ValueError("executor deadlines must be positive")
        self.configs, self.ttl_s = configs, ttl_s
        self.deadlines = (drain_timeout_s, startup_timeout_s, shutdown_timeout_s)
        self.clock, self.journal, self.events = clock, {}, []

    def execute(self, recommendation: Recommendation, snapshot: RuntimeSnapshot, *, ready=True):
        key = sha256(json.dumps(recommendation.to_dict(), sort_keys=True).encode()).hexdigest()
        if key in self.journal:
            return self.journal[key]
        def reject(reason):
            self.events.append({"event": "placement_rejected", "reason": reason})
            return Result("rejected", snapshot.placement, snapshot.workers, reason)
        if not snapshot.simulated or snapshot.placement not in self.configs:
            return reject("invalid runtime snapshot")
        now = self.clock()
        if (not math.isfinite(snapshot.observed_at) or snapshot.observed_at > now
                or now - snapshot.observed_at > self.ttl_s):
            return reject("stale runtime snapshot")
        if recommendation.schema_version != 1 or recommendation.action != "recommend":
            return reject("unsupported recommendation")
        if (any(name != config.placement for name, config in self.configs.items())
                or recommendation.current != snapshot.placement or recommendation.current not in self.configs
                or recommendation.candidate not in self.configs or recommendation.candidate == recommendation.current
                or not recommendation.transition):
            return reject("current placement mismatch or unsupported no-op")
        current, target = self.configs[recommendation.current], self.configs[recommendation.candidate]
        workers = {w.id: w for c in self.configs.values() for w in c.workers}
        active = set(snapshot.workers)
        ready_workers = set(snapshot.ready)
        if active != {w.id for w in current.workers} or not active <= ready_workers:
            return reject("runtime workers are not ready/current")
        if (set(snapshot.memory) != set(workers)
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) or value < 0 for value in snapshot.memory.values())):
            return reject("unknown or invalid resource evidence")
        # Reconstruct and verify exact membership path; never execute recommendation prose.
        for step in recommendation.transition:
            if step.action not in ("add", "remove") or step.worker not in workers or tuple(sorted(active)) != step.available_before:
                return reject("malformed transition")
            candidate = active | {step.worker} if step.action == "add" else active - {step.worker}
            if tuple(sorted(candidate)) != step.available_after or (step.action == "add" and step.worker in active) or (step.action == "remove" and step.worker not in active):
                return reject("malformed transition")
            for gpu in {g for c in self.configs.values() for h in c.hosts.values() for g in h.gpu_uuids}:
                if sum(snapshot.memory[w] for w in candidate if workers[w].gpu_uuid == gpu) > .8:
                    return reject("resource limit")
            if any(not any(workers[w].model == model and w in candidate and (w in ready_workers or w == step.worker and ready) for w in workers) for model in (row.id for row in current.models.values())):
                return reject("readiness would remove required model")
            # Simulated bounded lifecycle: deadlines are explicit gates, no external calls.
            timeout = self.deadlines[1 if step.action == "add" else 2]
            if timeout <= 0:
                return reject("lifecycle deadline")
            if step.action == "add" and not ready:
                return reject("startup readiness failed")
            if step.action == "add":
                ready_workers.add(step.worker)
            active = candidate
        if active != {w.id for w in target.workers}:
            return reject("transition target mismatch")
        result = Result("succeeded", target.placement, frozenset(active))
        self.journal[key] = result
        self.events.append({"event": "placement_succeeded", "recommendation": key, "workers": sorted(active), "simulated": True})
        return result
