"""Event-loop-owned registry and bounded dispatcher for independent GPU workers."""

import asyncio
import logging
import math
import os
import re
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import httpx

from .inference import ContextLimitError
from .model_router import CLOSE_TIMEOUT, DRAIN_TIMEOUT, Lease, RouterError, STOP_TIMEOUT, _observe
from .measurements import DurationWindow, parse_vllm_metrics
from .serving_config import ServingConfig
from .routing import Candidate, select
from .vllm_engine import VLLMEngine
from .worker_lifecycle import WorkerLifecycle

_nvml_initialized = False

logger = logging.getLogger("inference.workers")
PLACEMENT_COMPENSATION_TIMEOUT_S = 30


def _safe_startup_error(error):
    message = str(error)
    message = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", message)
    message = re.sub(r"(?i)(token|secret|password|api[-_]?key)([=: ]+)[^\s,;]+",
                     r"\1\2[REDACTED]", message)
    message = re.sub(r"(?i)(--?(?:api[-_]key|token|secret|password)(?:=|\s+))\S+",
                     r"\1[REDACTED]", message)
    message = message[:512]
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


@dataclass
class Observations:
    requests: dict = field(default_factory=lambda: {
        "completed": 0, "rejected": 0, "failed": 0, "disconnected": 0})
    errors: dict = field(default_factory=dict)
    completed_tokens: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0})
    queue_wait: DurationWindow = field(default_factory=DurationWindow)
    first_content: DurationWindow = field(default_factory=DurationWindow)
    e2e: DurationWindow = field(default_factory=DurationWindow)

    def record(self, outcome, code, duration_ms, queue_ms, first_ms, usage):
        self.requests[outcome] += 1
        if code:
            self.errors[code] = self.errors.get(code, 0) + 1
        self.e2e.record(duration_ms)
        self.queue_wait.record(queue_ms)
        self.first_content.record(first_ms)
        if outcome == "completed" and usage is not None:
            self.completed_tokens["prompt"] += usage["prompt_tokens"]
            self.completed_tokens["completion"] += usage["completion_tokens"]

    def snapshot(self, uptime):
        return {"requests": dict(self.requests), "errors": dict(self.errors),
                "completed_tokens": dict(self.completed_tokens),
                "completed_requests_per_second": self.requests["completed"] / uptime if uptime else None,
                "completed_output_tokens_per_second": (
                    self.completed_tokens["completion"] / uptime if uptime else None),
                "queue_wait_ms": self.queue_wait.snapshot(),
                "first_content_ms": self.first_content.snapshot(),
                "http_e2e_ms": self.e2e.snapshot()}


@dataclass(eq=False)
class Worker:
    definition: object
    engine: VLLMEngine
    state: str = "starting"
    generation: int = 0
    active: set = field(default_factory=set)
    queue: deque = field(default_factory=deque)
    available: asyncio.Event = field(default_factory=asyncio.Event)
    requests: dict = field(default_factory=lambda: {
        "completed": 0, "failed": 0, "canceled": 0, "timeout": 0, "rejected": 0})
    tokens: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0})
    ready_at: float | None = None
    last_error: str | None = None
    startup_error: str | None = None
    http: Observations = field(default_factory=Observations)
    vllm_sample: dict = field(default_factory=dict)
    vllm_sample_at: float | None = None
    vllm_ok: bool = False
    stop_task: asyncio.Task | None = None

    @property
    def inflight(self):
        return len(self.active) + len(self.queue)


class RemoteWorkerEngine:
    """Authenticated client for a separately launched worker on another host."""

    def __init__(self, definition):
        self.worker = definition
        self.base_url = definition.endpoint.rstrip("/")
        self.model = None
        self.process = None
        self._tokenizer = VLLMEngine(worker=definition)

    def is_alive(self):
        return self.model is not None

    async def prepare(self, model, messages, max_tokens):
        return await self._tokenizer.prepare(model, messages, max_tokens)

    async def start(self, model):
        token = os.environ.get(self.worker.service_token_env)
        if not token:
            raise RuntimeError("Worker service credential is not configured.")
        headers = {"authorization": f"Bearer {token}"}
        async with asyncio.timeout(self.worker.startup_timeout_s):
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                while True:
                    try:
                        health = await client.get(self.base_url + "/health", headers=headers)
                        models = await client.get(self.base_url + "/v1/models", headers=headers)
                        if (health.status_code == 200 and models.status_code == 200
                                and [row["id"] for row in models.json()["data"]] == [model]):
                            self.model = model
                            return
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(0.1)

    async def stop(self):
        self.model = None


class MultiWorkerManager:
    """Static workers, exact-model dispatch and per-worker bounded waiting."""
    def __init__(self, config: ServingConfig, *, engine_factory=None, mode="local", selector=select,
                 initial_workers=None):
        if mode not in {"local", "remote"}:
            raise ValueError("Worker mode must be local or remote.")
        if mode == "local" and any(row.host != "local" for row in config.workers):
            raise ValueError("Local worker management requires host ID 'local'.")
        if (mode == "remote" and initial_workers is not None
                and set(initial_workers) != {row.id for row in config.workers}):
            raise ValueError("Remote worker management requires the complete worker set.")
        self.config = config
        self.selector = selector
        self.mode = mode
        self.started = perf_counter()
        if engine_factory is None:
            credential_env_names = tuple(row.service_token_env for row in config.workers)
            engine_factory = (lambda definition: VLLMEngine(
                worker=definition, credential_env_names=credential_env_names)) if mode == "local" else RemoteWorkerEngine
        self.workers = {row.id: Worker(row, engine_factory(row)) for row in config.workers}
        selected_workers = set(self.workers if initial_workers is None else initial_workers)
        self.initial_workers = tuple(row.id for row in config.workers if row.id in selected_workers)
        if (not self.initial_workers or selected_workers != set(self.initial_workers)
                or initial_workers is not None and any(
                    not any(self.workers[key].definition.model == model.id for key in self.initial_workers)
                    for model in config.models.values())):
            raise ValueError("Initial workers must cover every configured model in the worker catalog.")
        for worker_id, worker in self.workers.items():
            if worker_id not in self.initial_workers:
                worker.state = "stopped"
        self.lifecycle = WorkerLifecycle(self)
        self._placement_lock = asyncio.Lock()
        self.placement_operation_lock = asyncio.Lock()
        self.active_placement = config.placement
        self.active_worker_ids = set(self.initial_workers)
        self.runtime_identity = {}
        self.runtime_launches = {}
        self.placement_receipts = {}
        self.placement_tasks = set()
        self.gateway_owner = None
        if mode == "local":
            for worker in self.workers.values():
                worker.engine.on_spawn = lambda process, worker=worker: self.lifecycle.spawned(worker, process)
        self.accepting = True
        self.closing = False
        self.tasks = set()
        self.health_task = None
        self.startup_tasks = set()
        self.shutdown_task = None
        self.cleanup_error = None
        self.shutdown_incomplete = False
        self.cleanup_pending = False
        self.events = deque(maxlen=2048)
        self.event_observer = None
        interval = float(os.environ.get("VLLM_METRICS_INTERVAL_S", "5"))
        if not math.isfinite(interval) or not 1 <= interval <= 60:
            raise ValueError("VLLM_METRICS_INTERVAL_S must be between 1 and 60 seconds.")
        self.metrics_interval = interval
        self.metrics_task = None
        self.http = Observations()
        self.model_http = {model.id: Observations() for model in config.models.values()}
        self.routing_cursor = {}
        self.routing_credits = {}
        self.routing_outcomes = {"reserved": 0, "server_busy": 0, "not_ready": 0}
        self.routing_decision = DurationWindow()

    def emit(self, event, worker=None, **fields):
        row = {"timestamp": perf_counter(), "event": event,
               "worker": worker.definition.id if worker else None, **fields}
        if worker is not None:
            row.setdefault("generation", worker.generation)
            row.setdefault("model", worker.definition.model)
        self.events.append(row)
        if self.event_observer is not None:
            try:
                self.event_observer(row)
            except Exception:
                # Evidence collection must never alter inference or lifecycle behavior.
                pass
        if worker is not None and event in {
            "ready", "startup_failed", "cleanup_failed", "unready", "worker_failed"
        }:
            self.lifecycle.publish_control_state(worker.definition.id)
        if event in {"startup_failed", "unready", "worker_failed"}:
            logger.warning("worker %s %s %s", worker.definition.id if worker else None,
                           event, " ".join(f"{key}={value}" for key, value in fields.items()))

    def snapshot(self):
        models = {}
        for model in self.config.models.values():
            replicas = [self.workers[key] for key in self.active_worker_ids
                        if self.workers[key].definition.model == model.id]
            ready = sum(w.state == "ready" for w in replicas)
            models[model.id] = {"ready": ready, "configured": len(replicas),
                                "status": "ready" if ready == len(replicas) else "degraded" if ready else "unavailable"}
        return {
            "ready": self.accepting and all(row["ready"] > 0 for row in models.values()),
            "placement": self.active_placement, "models": models,
            "workers": {w.definition.id: {
                "state": w.state, "model": w.definition.model,
                "revision": self._revision(w.definition.model), "host": w.definition.host,
                "physical_gpu_uuid": w.definition.gpu_uuid, "cuda_device": w.definition.cuda_device,
                "in_flight": len(w.active),
                "queued": len(w.queue),
                "queue_capacity": self.config.queue_capacity_per_worker, "error": w.last_error,
                "startup_ms": getattr(w.engine, "metadata", {}).get("startup_ms"),
            } for w in self.workers.values()},
        }

    def startup_diagnostics(self):
        return {worker_id: {
            "startup_error": worker.startup_error,
            "startup_log": worker.engine.startup_log() if hasattr(worker.engine, "startup_log") else "",
        } for worker_id, worker in self.workers.items()}

    def readiness(self):
        return {"ready": self.snapshot()["ready"]}

    def _revision(self, model_id):
        return next(model.revision for model in self.config.models.values() if model.id == model_id)

    async def _stop_worker(self, worker):
        if worker.stop_task is not None and worker.stop_task.done() and worker.stop_task.exception() is not None:
            worker.stop_task = None
        if worker.stop_task is None:
            async def stop():
                try:
                    await worker.engine.stop()
                    if worker.state != "unavailable" or self.closing:
                        worker.state = "stopped"
                except BaseException:
                    worker.state = "cleanup_failed"
                    raise
            worker.stop_task = asyncio.create_task(stop())
        await asyncio.wait_for(asyncio.shield(worker.stop_task), STOP_TIMEOUT)
        if self.closing and worker.state == "unavailable":
            worker.state = "stopped"

    async def start(self):
        if self.closing or (self.mode == "local" and not self.lifecycle.begin_manager()):
            return False
        fail_fast = os.environ.get("INFERENCE_VALIDATION_FAIL_FAST_STARTUP") == "1"
        startup_locks = {}

        async def start_engine(worker):
            if self.mode != "local":
                await worker.engine.start(worker.definition.model)
                return
            key = (worker.definition.host, worker.definition.gpu_uuid)
            lock = startup_locks.setdefault(key, asyncio.Lock())
            # vLLM profiles device-wide memory during initialization. Another
            # engine allocating on this GPU would corrupt that measurement.
            async with lock:
                if getattr(self, "require_runtime_identity", False) and isinstance(worker.engine, VLLMEngine):
                    nonce = uuid.uuid4().hex
                    directory = self.lifecycle._state_dir / "runtime-evidence" / nonce
                    directory.mkdir(mode=0o700, parents=True)
                    launch = {"directory": directory, "nonce": nonce}
                    await worker.engine.start(worker.definition.model, runtime_evidence=launch)
                    self._verify_replica_identity(worker, worker.generation, launch)
                else:
                    await worker.engine.start(worker.definition.model)
                    if (getattr(self, "require_runtime_identity", False)
                            and callable(getattr(worker.engine, "runtime_evidence", None))):
                        self._verify_replica_identity(
                            worker, worker.generation, None, worker.engine.runtime_evidence)

        async def start_worker(worker):
            try:
                if self.mode == "local":
                    self.lifecycle.worker_starting(worker)
                async with asyncio.timeout(worker.definition.startup_timeout_s):
                    await start_engine(worker)
                if self.mode == "local":
                    self.lifecycle.worker_started(worker)
                if self.closing:
                    return
                if worker.engine.model != worker.definition.model or not worker.engine.is_alive():
                    raise RuntimeError("Worker did not serve the configured model.")
                worker.state = "ready"
                worker.ready_at = perf_counter()
                worker.last_error = None
                self.emit("ready", worker)
            except asyncio.CancelledError:
                worker.state = "unavailable"
                worker.last_error = "startup_cancelled"
                worker.startup_error = "CancelledError: startup cancelled after sibling failure."
                self.emit("startup_failed", worker)
                raise
            except Exception as error:
                worker.state = "unavailable"
                worker.last_error = type(error).__name__
                worker.startup_error = _safe_startup_error(error)
                self.emit("startup_failed", worker)
                if not fail_fast:
                    try:
                        await self._stop_worker(worker)
                    except Exception:
                        worker.last_error = "cleanup_failed"

        self.startup_tasks = {asyncio.create_task(start_worker(self.workers[worker_id]))
                              for worker_id in self.initial_workers}
        try:
            if fail_fast:
                pending = set(self.startup_tasks)
                while pending:
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED)
                    if any(worker.state == "unavailable" for worker in self.workers.values()):
                        for task in pending:
                            task.cancel()
                        break
                await asyncio.gather(*self.startup_tasks, return_exceptions=True)
            else:
                await asyncio.gather(*self.startup_tasks)
        except asyncio.CancelledError:
            if not self.closing:
                await self.shutdown()
            raise
        if self.closing:
            return False
        self.health_task = asyncio.create_task(self._health_loop(), name="multi-gpu-worker-health")
        self.metrics_task = asyncio.create_task(self._metrics_loop(), name="vllm-metrics-poll")
        self.accepting = not self.lifecycle.transferred
        return any(w.state == "ready" for w in self.workers.values())

    async def start_replica(self, worker_id, *, expected_generation, deadline,
                            runtime_evidence_verifier=None):
        """Start a pre-registered local replica without taking gateway ownership."""
        if self.mode != "local" or self.closing or self.lifecycle.transferred or self.lifecycle._lock_file is None:
            raise RuntimeError("Live replica changes require an active local manager.")
        async with self._placement_lock:
            worker = self.workers.get(worker_id)
            if worker is None or worker.generation != expected_generation or worker.state != "stopped":
                raise RuntimeError("Replica state or generation changed before startup.")
            if any(pin.worker_id == worker_id for pin in self.lifecycle.pins.values()) or worker.active or worker.queue:
                raise RuntimeError("Replica has outstanding lifecycle work.")
            lifecycle_armed = False
            try:
                self.lifecycle.worker_starting(worker)
                lifecycle_armed = True
                worker.state = "starting"
                async with asyncio.timeout_at(deadline):
                    evidence_launch = None
                    if isinstance(worker.engine, VLLMEngine):
                        nonce = uuid.uuid4().hex
                        evidence_dir = (self.lifecycle._state_dir / "runtime-evidence" /
                                        f"{worker_id}-{expected_generation}-{nonce}")
                        evidence_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
                        evidence_launch = {"directory": evidence_dir, "nonce": nonce}
                        await worker.engine.start(worker.definition.model,
                                                  runtime_evidence=evidence_launch)
                    else:
                        if runtime_evidence_verifier is None:
                            raise RuntimeError(
                                "Live replica startup requires a vLLM engine with runtime GPU evidence.")
                        await worker.engine.start(worker.definition.model)
                    self.lifecycle.worker_started(worker)
                    if self.closing or worker.generation != expected_generation:
                        raise RuntimeError("Replica generation changed during startup.")
                    if worker.engine.model != worker.definition.model or not worker.engine.is_alive():
                        raise RuntimeError("Replica failed model readiness verification.")
                    self._verify_replica_identity(worker, expected_generation, evidence_launch,
                                                  runtime_evidence_verifier)
                    worker.state = "ready"
                    worker.ready_at = perf_counter()
                    self.emit("ready", worker, placement_operation="start_replica")
            except BaseException:
                worker.state = "unavailable"
                worker.last_error = "placement_start_failed"
                self.runtime_identity.pop((worker_id, expected_generation), None)
                if lifecycle_armed:
                    try:
                        async with asyncio.timeout(PLACEMENT_COMPENSATION_TIMEOUT_S):
                            await asyncio.shield(self.lifecycle.drain(worker_id))
                        worker.state = "stopped"
                    except BaseException:
                        worker.state = "cleanup_failed"
                else:
                    worker.state = "stopped"
                raise
            return worker.generation

    def _verify_replica_identity(self, worker, generation, evidence_launch, verifier=None):
        worker_id = worker.definition.id
        if isinstance(worker.engine, VLLMEngine):
            self.runtime_launches[(worker_id, generation)] = evidence_launch
            process = worker.engine.process
            if process is None or process.pid <= 1:
                raise RuntimeError("Replica process identity is unavailable.")
            from .gpu_runtime_evidence import verify_runtime_evidence
            process_rows = self._process_rows()
            runtime_evidence = verify_runtime_evidence(
                evidence_launch["directory"], worker.definition,
                evidence_launch["nonce"], process.pid, process_rows)
            processes_by_pid = {row["pid"]: row for row in process_rows}
            ancestry = []
            cursor = runtime_evidence["pid"]
            while cursor in processes_by_pid:
                row = processes_by_pid[cursor]
                ancestry.append(dict(row))
                if cursor == runtime_evidence["pgid"]:
                    break
                cursor = row["ppid"]
        else:
            runtime_evidence = verifier(
                worker.definition, generation)
            if not isinstance(runtime_evidence, dict) or any(
                    runtime_evidence.get(key) != worker.definition.gpu_uuid
                    for key in ("gpu_uuid",)):
                raise RuntimeError("Replica runtime GPU identity conflicts with placement.")
            ancestry = runtime_evidence.get("process_ancestry", [])
        self.runtime_identity[(worker_id, generation)] = {
            "worker": worker_id, "generation": generation,
            "gpu_uuid": runtime_evidence["gpu_uuid"],
            "cuda_ordinal": runtime_evidence["cuda_ordinal"],
            "visible_device_count": runtime_evidence["visible_device_count"],
            "pid": runtime_evidence["pid"], "pgid": runtime_evidence["pgid"],
            "start_ticks": runtime_evidence["start_ticks"],
            "evidence_source": runtime_evidence["source"],
            "worker_id": runtime_evidence.get("worker_id", worker_id),
            "revision": runtime_evidence.get("revision", self._revision(worker.definition.model)),
            "launch_nonce": runtime_evidence.get("nonce"),
            "process_parent_pid": runtime_evidence.get("ppid"),
            "process_ancestry": ancestry,
        }

    @staticmethod
    def _process_rows():
        """Read a fresh Linux process ancestry snapshot for runtime identity checks."""
        rows = []
        try:
            entries = list(Path("/proc").iterdir())
        except OSError as error:
            raise RuntimeError("Linux process evidence is unavailable.") from error
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                rows.append({"pid": int(entry.name), "ppid": int(fields[1]),
                             "pgid": int(fields[2]), "start_ticks": int(fields[19])})
            except (OSError, ValueError, IndexError):
                continue
        return rows

    async def drain_replica(self, worker_id, *, expected_generation, deadline, operation_id=None):
        """Stop new routing, wait for accepted work, then retire this generation."""
        if self.mode != "local" or self.closing:
            raise RuntimeError("Live replica removal requires an active local manager.")
        async with self._placement_lock:
            worker = self.workers.get(worker_id)
            if worker is None or worker.generation != expected_generation or worker.state != "ready":
                raise RuntimeError("Replica state or generation changed before drain.")
            if sum(w.state == "ready" and w.definition.model == worker.definition.model
                   for w in self.workers.values()) <= 1:
                raise RuntimeError("Cannot drain the last ready replica of a model.")
            worker.state = "draining"
            self.emit("placement_drain_started", worker, operation_id=operation_id,
                      phase="draining", active=len(worker.active), queued=len(worker.queue),
                      pins=sum(pin.worker_id == worker_id and pin.generation == expected_generation
                               for pin in self.lifecycle.pins.values()))
            try:
                async with asyncio.timeout_at(deadline):
                    while worker.inflight or any(
                            pin.worker_id == worker_id and pin.generation == expected_generation
                            for pin in self.lifecycle.pins.values()):
                        await asyncio.sleep(0.01)
                    await self.lifecycle.drain(worker_id)
                self.emit("placement_drain_completed", worker, operation_id=operation_id,
                          phase="retired", retired_generation=expected_generation)
            except BaseException:
                worker.last_error = "placement_drain_incomplete"
                raise
            return worker.generation

    async def commit_placement(self, target, worker_ids, *, expected_placement,
                               expected_worker_ids, operation_id, receipt):
        """Atomically publish a verified membership at the manager routing boundary."""
        if self.mode != "local" or self.closing or self.lifecycle.transferred or self.lifecycle._lock_file is None:
            raise RuntimeError("Placement commit requires an active local manager.")
        worker_ids = set(worker_ids)
        async with self._placement_lock:
            prior = self.placement_receipts.get(operation_id)
            if prior is not None:
                if prior.get("placement") != target or set(prior.get("workers", ())) != worker_ids:
                    raise RuntimeError("Placement operation ID conflicts with a committed receipt.")
                return dict(prior)
            if (self.active_placement != expected_placement
                    or self.active_worker_ids != set(expected_worker_ids)):
                raise RuntimeError("Placement source changed before activation.")
            if not worker_ids or any(key not in self.workers for key in worker_ids):
                raise RuntimeError("Target membership is not present in the worker catalog.")
            if any(self.workers[key].state != "ready" for key in worker_ids):
                raise RuntimeError("Every target replica must be ready before activation.")
            for model in self.config.models.values():
                if not any(self.workers[key].definition.model == model.id for key in worker_ids):
                    raise RuntimeError("Target placement removes the last replica of a model.")
            for key in worker_ids:
                worker = self.workers[key]
                if isinstance(worker.engine, VLLMEngine):
                    self._verify_replica_identity(worker, worker.generation,
                        self.runtime_launches[(key, worker.generation)])
            self.active_worker_ids = worker_ids
            self.active_placement = target
            committed = dict(receipt)
            committed["committed_at_monotonic"] = perf_counter()
            self.placement_receipts[operation_id] = committed
            self.emit("placement_committed", operation_id=operation_id, phase="committed",
                      source=expected_placement, target=target,
                      workers=sorted(worker_ids),
                      generations={key: self.workers[key].generation for key in sorted(worker_ids)})
            return dict(committed)

    @staticmethod
    def _quarantined(worker):
        return worker.state == "unavailable"

    async def _retire_failed_worker(self, worker):
        if self.mode != "local":
            return
        has_pins = any(pin.worker_id == worker.definition.id for pin in self.lifecycle.pins.values())
        # Native-only leader death needs no eager stop. Lifecycle pins require
        # generation retirement, and alive-but-unhealthy groups require cleanup.
        if not has_pins and (not worker.engine.is_alive() or worker.state == "ready"):
            return
        try:
            await self.lifecycle.drain(worker.definition.id)
        except Exception as error:
            worker.state = "cleanup_failed"
            worker.last_error = type(error).__name__
            self.emit("cleanup_failed", worker, reason=worker.last_error)

    async def _probe(self, worker, generation=None):
        if generation is not None and worker.generation != generation:
            return
        if worker.state in {"unavailable", "cleanup_failed"}:
            await self._retire_failed_worker(worker)
            return
        if worker.state != "ready":
            return
        alive = self.mode != "local" or worker.engine.is_alive()
        if not alive:
            valid = False
        else:
            token = os.environ.get(worker.definition.service_token_env, "")
            headers = {"authorization": f"Bearer {token}"} if token else {}
            try:
                async with httpx.AsyncClient(timeout=self.config.health_timeout_s, trust_env=False) as client:
                    health = await client.get(worker.engine.base_url + "/health", headers=headers)
                    models = await client.get(worker.engine.base_url + "/v1/models", headers=headers)
                    valid = (health.status_code == 200 and models.status_code == 200
                             and [item["id"] for item in models.json()["data"]] == [worker.definition.model])
            except Exception:
                valid = False
        if (generation is not None and worker.generation != generation) or self._quarantined(worker):
            return
        if not valid:
            worker.state = "unavailable"
            worker.last_error = "health_check_failed"
            self.emit("unready", worker)
            self._fail_queued(worker, "not_ready")
            for lease in list(worker.active):
                if lease.task and lease.task is not asyncio.current_task():
                    lease.task.cancel()
            await self._retire_failed_worker(worker)

    async def _health_loop(self):
        try:
            while not self.closing:
                await asyncio.sleep(self.config.health_interval_s)
                await asyncio.gather(*(self._probe(w, w.generation) for w in self.workers.values()))
        except asyncio.CancelledError:
            pass

    async def _poll_metrics(self, client):
        slots = asyncio.Semaphore(2)

        async def sample(worker):
            if worker.state != "ready":
                worker.vllm_ok = False
                return
            async with slots:
                token = os.environ.get(worker.definition.service_token_env)
                if not token:
                    worker.vllm_ok = False
                    return
                try:
                    async with asyncio.timeout(2):
                        async with client.stream("GET", worker.engine.base_url + "/metrics",
                                                 headers={"authorization": f"Bearer {token}"}) as response:
                            response.raise_for_status()
                            data = bytearray()
                            async for chunk in response.aiter_bytes():
                                if len(data) + len(chunk) > 262144:
                                    raise ValueError("Oversized vLLM metrics response.")
                                data.extend(chunk)
                    samples = parse_vllm_metrics(data.decode("utf-8"), worker.definition.model)
                    worker.vllm_sample = samples
                    worker.vllm_sample_at = perf_counter()
                    worker.vllm_ok = bool(samples)
                except (Exception, asyncio.CancelledError) as error:
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    worker.vllm_ok = False

        await asyncio.gather(*(sample(worker) for worker in self.workers.values()))

    async def _metrics_loop(self):
        try:
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                while not self.closing:
                    await asyncio.sleep(self.metrics_interval)
                    await self._poll_metrics(client)
        except asyncio.CancelledError:
            pass

    def record_http(self, model, worker, outcome, code, duration_ms, queue_ms, first_ms, usage):
        self.http.record(outcome, code, duration_ms, queue_ms, first_ms, usage)
        if model in self.model_http:
            self.model_http[model].record(outcome, code, duration_ms, queue_ms, first_ms, usage)
        if worker is not None:
            worker.http.record(outcome, code, duration_ms, queue_ms, first_ms, usage)

    def submit(self, body, request_id):
        start = perf_counter()
        if not self.accepting:
            self.routing_outcomes["not_ready"] += 1
            raise RouterError()
        candidates = {w.definition.id: w for w in self.workers.values()
            if w.definition.id in self.active_worker_ids
            and w.definition.model == body.model and w.state == "ready"
            and (len(w.active) < w.definition.max_sequences
                 or len(w.queue) < self.config.queue_capacity_per_worker)}
        if not candidates:
            ready = [w for w in self.workers.values()
                     if w.definition.id in self.active_worker_ids
                     and w.definition.model == body.model and w.state == "ready"]
            if ready:
                rejected = min(ready, key=lambda w: (w.inflight, w.definition.id))
                rejected.requests["rejected"] += 1
                self.routing_outcomes["server_busy"] += 1
                raise RouterError(429, "server_busy", "All replicas for the requested model are saturated.")
            self.routing_outcomes["not_ready"] += 1
            raise RouterError(503, "not_ready", "The requested model is unavailable.")
        view = tuple(Candidate(w.definition.id, w.inflight, len(w.queue), w.definition.capacity_weight)
                     for w in candidates.values())
        selected, next_credits = self.selector(view, self.config.policy,
                                        self.routing_cursor.get(body.model),
                                        self.routing_credits.get(body.model, {}))
        if selected not in candidates:
            raise RouterError(503, "not_ready", "The selected worker is ineligible.")
        worker = candidates[selected]
        lease = Lease(request_id, body, asyncio.get_running_loop().create_future())
        lease.ready.add_done_callback(_observe)
        lease.worker, lease.worker_generation = worker, worker.generation
        if self.mode == "local":
            try:
                if self.gateway_owner is None:
                    self.gateway_owner = self.lifecycle.acquire("gateway", native=True)
                self.lifecycle.pin(self.gateway_owner, worker.definition.id, worker.generation, request_id)
            except Exception:
                self._release_gateway_owner()
                raise RouterError(503, "not_ready", "The selected worker became unavailable.") from None
        if len(worker.active) < worker.definition.max_sequences:
            worker.active.add(lease)
        else:
            worker.queue.append(lease)
        self.routing_cursor[body.model] = selected
        self.routing_credits[body.model] = next_credits
        self.routing_outcomes["reserved"] += 1
        self.routing_decision.record((perf_counter() - start) * 1000)
        self.emit("queued", worker, request_id=request_id, policy=self.config.policy,
                  phase="reserved")
        task = asyncio.create_task(self._prepare(lease), name=f"prepare-{worker.definition.id}")
        lease.prepare_task = task
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return lease

    def _release_gateway_owner(self):
        if self.gateway_owner is not None and not self.lifecycle.pins:
            self.lifecycle.disconnect(self.gateway_owner)
            self.gateway_owner = None

    def authorize_dispatch(self, lease):
        if self.mode == "local":
            try:
                self.lifecycle.authorize_dispatch(self.gateway_owner, lease.worker.definition.id,
                                                  lease.worker_generation, lease.request_id)
            except Exception:
                raise RouterError(503, "not_ready", "The selected worker became unavailable.") from None

    async def _prepare(self, lease):
        worker = lease.worker
        try:
            prepare = (self.lifecycle.prepare(self.gateway_owner, worker.definition.id,
                                              lease.worker_generation, lease.request_id,
                                              lease.request.model,
                                              [message.model_dump() for message in lease.request.messages],
                                              lease.request.max_tokens)
                       if self.mode == "local" else worker.engine.prepare(
                           lease.request.model, [message.model_dump() for message in lease.request.messages],
                           lease.request.max_tokens))
            lease.prepared = await prepare
            while lease in worker.queue:
                worker.available.clear()
                if lease not in worker.queue:
                    break
                await worker.available.wait()
            if worker.generation != lease.worker_generation or worker.state not in {"ready", "draining"}:
                raise RouterError(503, "not_ready", "The selected worker became unavailable.")
            if lease not in worker.active:
                raise RouterError(503, "not_ready", "The selected worker lost its admission slot.")
            lease.ready_at = perf_counter()
            lease.ready.set_result(lease)
            self.emit("admitted", worker, request_id=lease.request_id, phase="admitted")
        except asyncio.CancelledError:
            self.cancel_waiting(lease)
            raise
        except Exception as error:
            if lease in worker.queue:
                worker.queue.remove(lease)
            if lease in worker.active:
                worker.active.remove(lease)
                self._promote(worker)
            if not lease.ready.done():
                if isinstance(error, RouterError):
                    public = error
                elif isinstance(error, ContextLimitError):
                    public = RouterError(400, "context_length_exceeded", "Prompt and output exceed the supported context.")
                else:
                    public = RouterError(503, "engine_failed", "The selected worker could not prepare the request.")
                    if not self._quarantined(worker):
                        worker.state = "unavailable"
                        worker.last_error = type(error).__name__
                        self.emit("worker_failed", worker, reason=worker.last_error)
                        self._fail_queued(worker, "not_ready")
                lease.ready.set_exception(public)
            worker.requests["failed"] += 1
            if self.mode == "local":
                self.lifecycle.release(self.gateway_owner, worker.definition.id, lease.request_id)
                self._release_gateway_owner()
            worker.available.set()

    def cancel_waiting(self, lease, outcome="canceled"):
        worker = getattr(lease, "worker", None)
        if worker is None or lease.dispatched:
            return
        removed = False
        if lease in worker.queue:
            worker.queue.remove(lease)
            removed = True
        if lease in worker.active:
            worker.active.remove(lease)
            removed = True
            self._promote(worker)
        if removed:
            task = getattr(lease, "prepare_task", None)
            if task is not None and task is not asyncio.current_task() and not task.done():
                task.cancel()
            if not lease.ready.done():
                lease.ready.cancel()
            worker.requests[outcome] += 1
            if self.mode == "local":
                self.lifecycle.release(self.gateway_owner, worker.definition.id, lease.request_id)
                self._release_gateway_owner()
            self.emit("canceled", worker, request_id=lease.request_id)
            worker.available.set()

    def _promote(self, worker):
        while worker.queue and len(worker.active) < worker.definition.max_sequences:
            lease = worker.queue.popleft()
            worker.active.add(lease)
        worker.available.set()

    def _fail_queued(self, worker, code):
        failed = False
        while worker.queue:
            lease = worker.queue.popleft()
            failed = True
            worker.requests["failed"] += 1
            if self.mode == "local":
                self.lifecycle.release(self.gateway_owner, worker.definition.id, lease.request_id)
                self._release_gateway_owner()
            if not lease.ready.done():
                lease.ready.set_exception(RouterError(503, code, "The selected worker became unavailable."))
            task = lease.prepare_task
            if task is not None and task is not asyncio.current_task() and not task.done():
                task.cancel()
        if failed:
            worker.available.set()

    async def release(self, lease, completed, outcome=None):
        worker = lease.worker
        outcome = outcome or ("completed" if completed else "failed")
        self.cancel_waiting(lease, outcome)
        if lease not in worker.active:
            if not completed and lease.dispatched and not self.closing:
                await self._retire_failed_worker(worker)
            return
        if lease.upstream is not None:
            try:
                async with asyncio.timeout(CLOSE_TIMEOUT):
                    await lease.upstream.aclose()
            except Exception:
                completed, outcome = False, "failed"
                if not self._quarantined(worker):
                    worker.state = "unavailable"
                    worker.last_error = "upstream_close_failed"
                    self.emit("worker_failed", worker, reason=worker.last_error)
                    self._fail_queued(worker, "not_ready")
        worker.active.remove(lease)
        worker.requests[outcome] += 1
        if lease.usage is not None:
            worker.tokens["prompt"] += lease.usage["prompt_tokens"]
            worker.tokens["completion"] += lease.usage["completion_tokens"]
        self.emit("released", worker, request_id=lease.request_id, outcome=outcome,
                  phase="settled", http_status=lease.http_status,
                  error_code=lease.error_code, usage=lease.usage)
        uncertain = False
        if self.mode == "local":
            uncertain = not self.lifecycle.release(self.gateway_owner, worker.definition.id,
                                                   lease.request_id, completed=completed)
            self._release_gateway_owner()
        if uncertain and not self.closing:
            worker.state = "unavailable"
            worker.last_error = "completion_unconfirmed"
            self.emit("unready", worker)
            self._fail_queued(worker, "not_ready")
            for other in list(worker.active):
                if other.task and other.task is not asyncio.current_task():
                    other.task.cancel()
            await self._retire_failed_worker(worker)
        elif not completed and lease.dispatched and not self.closing:
            if self.mode == "local" and not worker.engine.is_alive():
                worker.state = "unavailable"
                worker.last_error = "process_exited"
                self.emit("unready", worker)
                self._fail_queued(worker, "not_ready")
                await self._retire_failed_worker(worker)
        self._promote(worker)

    def fail(self, reason="upstream_failed", exclude=None):
        worker = getattr(exclude, "worker", None) if exclude is not None else None
        if worker is None:
            return
        if not self._quarantined(worker):
            worker.state = "unavailable"
            worker.last_error = reason
        self.emit("worker_failed", worker, reason=reason)
        self._fail_queued(worker, "not_ready")

    def metrics(self):
        uptime = perf_counter() - self.started
        workers = self.snapshot()["workers"]
        for worker_id, row in workers.items():
            ready_at = self.workers[worker_id].ready_at
            row["ready_seconds_after_start"] = (
                round(ready_at - self.started, 3) if ready_at is not None else None)
            worker = self.workers[worker_id]
            age = perf_counter() - worker.vllm_sample_at if worker.vllm_sample_at is not None else None
            fresh = worker.vllm_ok and age is not None and age <= 2 * self.metrics_interval
            row["vllm"] = {
                "status": "available" if fresh else "stale" if age is not None else "unavailable",
                "sample_age_seconds": round(age, 3) if age is not None else None,
                "num_requests_running": worker.vllm_sample.get("num_requests_running") if fresh else None,
                "num_requests_waiting": worker.vllm_sample.get("num_requests_waiting") if fresh else None,
                "kv_cache_usage_fraction": (
                    worker.vllm_sample.get("kv_cache_usage_perc", worker.vllm_sample.get("gpu_cache_usage_perc"))
                    if fresh else None),
                "num_preemptions": (
                    worker.vllm_sample.get("num_preemptions_total", worker.vllm_sample.get("num_preemptions"))
                    if fresh else None),
            }
            row["http"] = worker.http.snapshot(uptime)
        worker_counts = {w.definition.id: {
            **w.requests, "prompt_tokens": w.tokens["prompt"], "completion_tokens": w.tokens["completion"],
        } for w in self.workers.values()}
        models = {}
        for model in self.config.models.values():
            members = [self.workers[key] for key in self.active_worker_ids
                       if self.workers[key].definition.model == model.id]
            historical = [w for w in self.workers.values() if w.definition.model == model.id]
            models[model.id] = {"ready": sum(w.state == "ready" for w in members),
                "requests": {key: sum(w.requests[key] for w in historical)
                             for key in ("completed", "failed", "canceled", "timeout", "rejected")},
                "tokens": {"prompt": sum(w.tokens["prompt"] for w in historical),
                           "completion": sum(w.tokens["completion"] for w in historical)},
                "http": self.model_http[model.id].snapshot(uptime)}
        devices = {}
        for host_id, host in self.config.hosts.items():
            for gpu_uuid in host.gpu_uuids:
                key = (host_id, gpu_uuid)
                sample = self._nvml_sample(gpu_uuid) if self.mode == "local" and host_id == "local" else None
                devices[key] = {"host": key[0], "physical_gpu_uuid": key[1],
                    "utilization_percent": None, "memory_used_bytes": None,
                    "memory_total_bytes": None, "telemetry": "unavailable"}
                if sample is not None:
                    devices[key].update(sample)
        return {"uptime_seconds": round(uptime, 3),
                "placement": self.active_placement,
                "active_worker_ids": sorted(self.active_worker_ids),
                "workers": workers, "worker_requests": worker_counts,
                "models": models, "physical_gpus": list(devices.values()),
                "http": self.http.snapshot(uptime),
                "routing": {"policy": self.config.policy, "outcomes": dict(self.routing_outcomes),
                            "decision_ms": self.routing_decision.snapshot()},
                "vllm_metrics_interval_seconds": self.metrics_interval}

    def _nvml_sample(self, gpu_uuid):
        global _nvml_initialized
        try:
            import pynvml
            if not _nvml_initialized:
                pynvml.nvmlInit()
                _nvml_initialized = True
            handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode())
            usage = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            return {"name": name, "utilization_percent": usage.gpu,
                    "memory_used_bytes": memory.used, "memory_total_bytes": memory.total,
                    "telemetry": "available"}
        except Exception:
            return None

    async def shutdown(self):
        self.accepting = False
        self.closing = True
        self.lifecycle.manager_stopping()
        if self.shutdown_task is not None and self.shutdown_task.done() and (
                self.shutdown_task.cancelled() or self.shutdown_task.exception() is not None):
            self.shutdown_task = None
        if self.shutdown_task is None:
            self.shutdown_task = asyncio.create_task(self._shutdown())
        await asyncio.shield(self.shutdown_task)

    async def _shutdown(self):
        self.cleanup_pending = False
        placement_tasks = [task for task in self.placement_tasks
                           if task is not asyncio.current_task() and not task.done()]
        for task in placement_tasks:
            task.cancel()
        if placement_tasks:
            done, pending = await asyncio.wait(placement_tasks, timeout=DRAIN_TIMEOUT)
            await asyncio.gather(*done, return_exceptions=True)
            if pending:
                self.shutdown_incomplete = True
                self.cleanup_pending = True
        for task in self.startup_tasks:
            task.cancel()
        if self.startup_tasks:
            done, pending = await asyncio.wait(self.startup_tasks, timeout=DRAIN_TIMEOUT)
            await asyncio.gather(*done, return_exceptions=True)
            if pending:
                self.shutdown_incomplete = True
                self.cleanup_pending = True
        if self.health_task:
            self.health_task.cancel()
            await asyncio.gather(self.health_task, return_exceptions=True)
        if self.metrics_task:
            self.metrics_task.cancel()
            await asyncio.gather(self.metrics_task, return_exceptions=True)
        for worker in self.workers.values():
            self._fail_queued(worker, "not_ready")
        for task in list(self.tasks):
            if not task.cancelling():
                task.cancel()
        if self.tasks:
            done, pending = await asyncio.wait(self.tasks, timeout=DRAIN_TIMEOUT)
            await asyncio.gather(*done, return_exceptions=True)
            if pending:
                self.shutdown_incomplete = True
                self.cleanup_pending = True
        if any(lease.prepare_task is not None and not lease.prepare_task.done()
               for worker in self.workers.values()
               for lease in (*worker.active, *worker.queue)):
            self.shutdown_incomplete = True
            self.cleanup_pending = True
        for worker in self.workers.values():
            for lease in list(worker.active):
                if lease.task and lease.task is not asyncio.current_task():
                    lease.task.cancel()
        try:
            async with asyncio.timeout(DRAIN_TIMEOUT):
                while any(w.active for w in self.workers.values()):
                    await asyncio.sleep(0.01)
        except TimeoutError:
            self.shutdown_incomplete = True
            self.cleanup_pending = True
        active = [worker for worker in self.workers.values()
                  if worker.engine.is_alive() or worker.state not in {"stopped", "starting"}]
        if self.mode == "local" and self.lifecycle._lock_file is not None:
            # Health failure can already have retired this worker's generation
            # while retaining its unavailable state for diagnostics. Do not try
            # to drain the newly advanced, never-started generation at shutdown.
            active = [worker for worker in active
                      if worker.definition.id in self.lifecycle._current_generations]
            stopped = await asyncio.gather(*(self.lifecycle.drain(worker.definition.id)
                                            for worker in active), return_exceptions=True)
        else:
            stopped = await asyncio.gather(*(self._stop_worker(worker)
                                            for worker in active), return_exceptions=True)
        if any(isinstance(result, BaseException) for result in stopped):
            self.cleanup_pending = True
        if (self.mode == "local" and self.lifecycle._lock_file is not None
                and not self.cleanup_pending and not self.lifecycle.finish_manager()):
            self.cleanup_pending = True
        self.cleanup_error = bool(self.cleanup_error or self.cleanup_pending)
        if self.cleanup_pending:
            raise RuntimeError("At least one worker process group failed cleanup.")
