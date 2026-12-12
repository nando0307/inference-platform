"""Bounded, in-process control of a normal HTTP gateway for D/B acceptance."""

import argparse
import asyncio
import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path

import httpx
import uvicorn

from .live_placement_adapter import catalog_config
from .model_router import create_app
from .serving_config import load_config
from .vllm_engine import HIGH_MODEL, LOW_MODEL

REQUEST_LIMIT = 4096
EVENT_LIMIT = 16384
RESPONSE_LIMIT = 1024 * 1024
REQUEST_TIMEOUT_S = 180
DEFAULT_MAX_TOKENS = 8
DRAIN_CONTINUITY_MAX_TOKENS = 64
REQUEST_ID = re.compile(r"^[0-9a-f]{32}$")
MODEL_IDS = {"small": LOW_MODEL, "large": HIGH_MODEL}
MINIMUM_BUDGET = 720 + 360 + 90 + 180 + 30 + 30 + 58
REQUIRED_CHECKS = {
    "round-trip": {
        "initial_D", "warmups_valid", "added_replica_ready", "no_precommit_admission",
        "B_membership", "added_replica_served", "drain_overlap_completed",
        "D_to_B_continuity", "B_to_D_large_continuity",
        "no_admission_after_drain", "removal_succeeded", "added_generation_retired_once", "retained_identities",
        "restored_D", "all_requests_valid", "evidence_within_bounds", "cleanup_complete",
    },
    "compensation": {
        "initial_D", "warmups_valid", "failure_injected_after_readiness",
        "compensation_continuity",
        "activation_not_committed", "executor_rolled_back", "journal_rolled_back",
        "fresh_D_after_compensation", "added_replica_never_served", "added_generation_retired_once",
        "retained_identities", "restored_D", "all_requests_valid", "evidence_within_bounds",
        "cleanup_complete",
    },
}


def _request_finished_in_window(row, start, end, *, model=None, worker=None):
    if row.get("outcome") != "completed":
        return False
    if model is not None and row.get("model") != model:
        return False
    if worker is not None and row.get("worker") != worker:
        return False
    admitted = row.get("admitted_at_monotonic")
    eof = row.get("http_eof_at_monotonic")
    released = row.get("released_at_monotonic")
    return all(type(value) in (int, float) and start <= value <= end
               for value in (admitted, eof, released)) and admitted <= released and admitted <= eof


def _operation_window(evidence, operation_id, started, terminal, *, before=None):
    end = min(terminal, before) if before is not None else terminal
    rows = [row for row in evidence.requests
            if _request_finished_in_window(row, started, end)]
    return {
        "operation_id": operation_id,
        "started_at_monotonic": started,
        "terminal_at_monotonic": terminal,
        "request_ids": [row["request_id"] for row in rows if row.get("request_id")],
        "completed_models": sorted({row["model"] for row in rows}),
    }


def preflight(configs, scenario, budget):
    catalog, initial = catalog_config(configs, "D")
    if scenario not in REQUIRED_CHECKS:
        raise ValueError("Unknown live experiment scenario.")
    if set(configs) != {"B", "D"}:
        raise ValueError("Live acceptance requires exactly the B and D layouts.")
    if type(budget) is not int or budget < MINIMUM_BUDGET or budget > 1800:
        raise ValueError(f"Experiment budget must be between {MINIMUM_BUDGET} and 1800 seconds.")
    if {model.id for model in catalog.models.values()} != set(MODEL_IDS.values()):
        raise ValueError("Serving configurations do not contain the two pinned acceptance models.")
    sequence = ["D", "B", "D"]
    return catalog, initial, {
        "mode": "live", "acceptance_id": "live-db-t4-v2", "scenario": scenario,
        "source": "D", "routing_policy": catalog.policy, "routing_policy_source": "D",
        "attempted_sequence": sequence,
        "budget_seconds": budget, "gpu_count": 2, "added_worker": "small-1",
        "memory_reserve": 0.1,
        "startup_capacity_policy": "experimental-declared-budget-on-idle-gpu",
        "hardware_validated": False,
    }


def _private_directory(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(path, 0o700)
    return path


def _atomic_json(path, payload):
    path = Path(path)
    fd, temporary_name = tempfile.mkstemp(prefix=".summary-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


class Evidence:
    """Bounded experiment-owned collector for manager and HTTP observations."""

    EVENT_FIELDS = {
        "timestamp", "event", "worker", "generation", "request_id", "model",
        "operation_id", "phase", "outcome", "http_status", "error_code", "usage",
        "source", "target", "workers", "generations", "retired_generation",
        "active", "queued", "pins", "policy", "placement_operation",
    }

    def __init__(self, phase=lambda: "startup"):
        self.phase = phase
        self.events = []
        self.requests = []
        self.event_overflow = False
        self.request_overflow = False
        self.changed = asyncio.Event()

    def observe_event(self, source):
        if source.get("event") not in {
            "ready", "startup_failed", "cleanup_failed", "unready", "worker_failed",
            "queued", "admitted", "canceled", "released", "placement_drain_started",
            "placement_drain_completed", "placement_committed", "activation_failure_injected",
            "continuity_barrier_reached", "continuity_barrier_released",
        }:
            return
        if len(self.events) >= EVENT_LIMIT:
            self.event_overflow = True
            self.changed.set()
            return
        row = {key: source[key] for key in self.EVENT_FIELDS if key in source}
        row["experiment_phase"] = self.phase()
        self.events.append(row)
        self.changed.set()

    def add_request(self, row):
        if len(self.requests) >= REQUEST_LIMIT:
            self.request_overflow = True
            self.changed.set()
            return
        self.requests.append(row)
        self.changed.set()

    def event_rows(self, request_id):
        return [row for row in self.events if row.get("request_id") == request_id]

    def request_rows(self, *, model=None, worker=None, outcome=None, start=0):
        return [row for row in self.requests[start:]
                if (model is None or row.get("model") == model)
                and (worker is None or row.get("worker") == worker)
                and (outcome is None or row.get("outcome") == outcome)]

    async def wait_for(self, predicate, deadline):
        while not predicate():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            self.changed.clear()
            if predicate():
                return True
            try:
                await asyncio.wait_for(self.changed.wait(), remaining)
            except TimeoutError:
                return predicate()
        return True


def _failure_code(error):
    if isinstance(error, TimeoutError):
        return "request_timeout"
    if isinstance(error, httpx.HTTPStatusError):
        return "http_rejected"
    if isinstance(error, httpx.TimeoutException):
        return "request_timeout"
    if isinstance(error, httpx.HTTPError):
        return "transport_failed"
    if isinstance(error, (ValueError, TypeError, KeyError)):
        return "invalid_completion"
    if isinstance(error, RuntimeError):
        known_failures = {
            "Gateway exited before startup.": "gateway_exited_before_startup",
            "warmup_completion_invalid": "warmup_completion_invalid",
            "initial_D_not_verified": "initial_D_not_verified",
            "addition_failed": "addition_failed",
            "B_activation_observation_invalid": "B_activation_observation_invalid",
            "activation_injection_precondition_failed": "activation_injection_precondition_failed",
            "scenario_acceptance_checks_failed": "scenario_acceptance_checks_failed",
            "manager_unavailable_for_cleanup_proof": "manager_unavailable_for_cleanup_proof",
            "evidence_bounds_exceeded": "evidence_bounds_exceeded",
        }
        return known_failures.get(str(error), "request_failed")
    return "request_failed"


def validate_public_completion(body, *, status, content_type, request_id, model,
                               max_tokens=DEFAULT_MAX_TOKENS, min_tokens=0):
    """Apply the same strict JSON and identity contract to every measured response."""
    if status != 200:
        raise ValueError("http_status_not_success")
    if content_type.split(";", 1)[0].strip().lower() != "application/json":
        raise ValueError("invalid_content_type")
    if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
        raise ValueError("missing_or_invalid_request_id")
    from benchmarks.workload_generator.executor import _strict_json, _validate_json_completion

    completion_json = _strict_json(body)
    record = {"model": model, "max_tokens": max_tokens}

    class PublicResponse:
        headers = {"x-request-id": request_id}

    usage = _validate_json_completion(completion_json, record, PublicResponse())
    if usage["completion_tokens"] < min_tokens:
        raise ValueError("completion_below_minimum")
    if min_tokens:
        ids = completion_json["choices"][0].get("token_ids")
        if (not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids)
                or len(ids) != usage["completion_tokens"]):
            raise ValueError("completion_token_identity_mismatch")
    return completion_json, usage


async def experiment(configs, scenario, budget, output, *, host="127.0.0.1", port=8000):
    catalog, initial, packet = preflight(configs, scenario, budget)
    output = _private_directory(output)
    summary = {
        "schema_version": 1, "acceptance_id": "live-db-t4-v2", "status": "running",
        "packet": packet, "observed_placements": [], "checks": {}, "operations": [],
        "operation_windows": [],
        "request_rows": [], "event_rows": [], "snapshots": [], "worker_runtime_identity": {},
        "evidence_bounds": {"request_limit": REQUEST_LIMIT, "event_limit": EVENT_LIMIT},
    }
    for worker in catalog.workers:
        os.environ[worker.service_token_env] = secrets.token_urlsafe(32)
    token = secrets.token_urlsafe(32)
    os.environ["INFERENCE_API_TOKEN"] = token
    os.environ["ROUTING_BACKEND"] = "python"
    app = create_app(config=catalog, initial_workers=initial, placement_configs=configs)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port,
                                           workers=1, access_log=False))
    server.install_signal_handlers = lambda: None
    serving = asyncio.create_task(server.serve(), name="live-placement-gateway")
    stop_traffic = asyncio.Event()
    phase = ["startup"]
    evidence = Evidence(lambda: phase[0])
    traffic_task = None
    experiment_deadline = asyncio.get_running_loop().time() + budget - 58

    def checkpoint():
        summary["request_rows"] = evidence.requests
        summary["event_rows"] = evidence.events
        summary["evidence_bounds"].update(
            request_overflow=evidence.request_overflow,
            event_overflow=evidence.event_overflow,
            request_count=len(evidence.requests), event_count=len(evidence.events),
        )
        _atomic_json(output / "experiment.json", summary)

    def record_operation(result):
        summary["operations"].append(result)
        summary["snapshots"].append({
            "phase": phase[0], "operation_id": result.get("operation_id"),
            "observed_at": time.time(), "manager": manager.snapshot(),
            "lifecycle": manager.lifecycle.snapshot(),
        })
        checkpoint()

    async def periodic_checkpoint():
        while not stop_traffic.is_set():
            try:
                await asyncio.wait_for(stop_traffic.wait(), 5)
            except TimeoutError:
                checkpoint()

    checkpoint_task = asyncio.create_task(periodic_checkpoint(), name="live-evidence-checkpoint")
    manager = None
    traffic_counter = {"pairs": 0}
    phase[0] = "gateway_startup"
    try:
        async with asyncio.timeout_at(experiment_deadline):
            while not server.started:
                if serving.done():
                    await serving
                    raise RuntimeError("Gateway exited before startup.")
                await asyncio.sleep(0.05)
            manager = app.state.manager
            manager.event_observer = evidence.observe_event
            summary["observed_placements"].append(manager.active_placement)
            summary["worker_runtime_identity"] = {
                f"{worker_id}:{generation}": identity
                for (worker_id, generation), identity in manager.runtime_identity.items()
            }
            retained = {
                worker_id: {
                    "generation": manager.workers[worker_id].generation,
                    "runtime_identity": manager.runtime_identity.get(
                        (worker_id, manager.workers[worker_id].generation)),
                }
                for worker_id in initial
            }
            async with httpx.AsyncClient(
                base_url=f"http://{host}:{port}", trust_env=False,
                follow_redirects=False, timeout=None,
                headers={"authorization": f"Bearer {token}"},
            ) as client:
                async def inspect_snapshot(label):
                    rows = {"phase": label, "observed_at": time.time(), "http": {}}
                    for name, path in (("health", "/health"), ("ready", "/ready"),
                                       ("metrics", "/metrics")):
                        response = await client.get(path, timeout=5)
                        rows["http"][name] = {"status": response.status_code}
                        if name == "metrics" and response.status_code == 200:
                            rows["http"][name]["body"] = response.json()
                        elif name == "ready" and response.status_code == 200:
                            rows["http"][name]["body"] = response.json()
                    rows["manager"] = manager.snapshot()
                    rows["lifecycle"] = manager.lifecycle.snapshot()
                    summary["snapshots"].append(rows)
                    checkpoint()
                    return rows

                continuity_marker = secrets.token_hex(16)

                async def completion(label, model_name, *, max_tokens=DEFAULT_MAX_TOKENS,
                                     min_tokens=0):
                    model_id = MODEL_IDS[model_name]
                    sent_at = time.perf_counter()
                    row = {
                        "phase": label, "model": model_id, "scheduled_at_monotonic": sent_at,
                        "request_started_at_monotonic": sent_at,
                        "requested_max_tokens": max_tokens,
                        "requested_min_tokens": min_tokens,
                        "outcome": "failed", "error_code": "request_failed",
                    }
                    payload = {"model": model_id,
                               "messages": [{"role": "user", "content": "Say hello"}],
                               "max_tokens": max_tokens, "min_tokens": min_tokens,
                               "temperature": 0, "top_p": 1,
                               "stream": False}
                    request_deadline = min(
                        experiment_deadline,
                        asyncio.get_running_loop().time() + REQUEST_TIMEOUT_S,
                    )

                    def record_cancelled():
                        timed_out = asyncio.get_running_loop().time() >= request_deadline
                        row.update(outcome="timeout" if timed_out else "cancelled",
                                   error_code="request_timeout" if timed_out else "request_cancelled")
                        row.setdefault("completed_at_monotonic", time.perf_counter())
                        row["duration_ms"] = (row["completed_at_monotonic"] - sent_at) * 1000
                        evidence.add_request(row)

                    try:
                        remaining = request_deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            raise TimeoutError("request deadline")
                        async with asyncio.timeout(remaining):
                            async with client.stream(
                                "POST", "/v1/chat/completions", json=payload,
                                headers={"x-live-placement-probe": continuity_marker}
                                if label == "B-attribution-probe" and model_name == "large" else None,
                                timeout=min(REQUEST_TIMEOUT_S, remaining),
                            ) as response:
                                row["http_status"] = response.status_code
                                request_id = response.headers.get("x-request-id")
                                if isinstance(request_id, str) and REQUEST_ID.fullmatch(request_id):
                                    row["request_id"] = request_id
                                if response.status_code != 200:
                                    raise httpx.HTTPStatusError(
                                        "Gateway rejected acceptance request.", request=response.request,
                                        response=response)
                                content_type = response.headers.get("content-type", "")
                                body = bytearray()
                                async for chunk in response.aiter_bytes():
                                    if len(body) + len(chunk) > RESPONSE_LIMIT:
                                        raise ValueError("oversized_response")
                                    body.extend(chunk)
                                completion_json, usage = validate_public_completion(
                                    bytes(body), status=response.status_code,
                                    content_type=content_type, request_id=row.get("request_id"),
                                    model=model_id, max_tokens=max_tokens, min_tokens=min_tokens)
                                row["http_eof_at_monotonic"] = time.perf_counter()
                                row.update({"outcome": "completed", "error_code": None,
                                    "completion_id": completion_json["id"], "finish_reason":
                                    completion_json["choices"][0]["finish_reason"],
                                    "usage": {key: usage[key] for key in (
                                        "prompt_tokens", "completion_tokens", "total_tokens")},
                                    "body_bytes": len(body)})
                    except BaseException as error:
                        if isinstance(error, asyncio.CancelledError):
                            record_cancelled()
                            raise
                        if isinstance(error, (TimeoutError, httpx.TimeoutException)):
                            row["outcome"] = "timeout"
                        row["error_code"] = _failure_code(error)
                        if isinstance(error, httpx.HTTPStatusError):
                            row["http_status"] = error.response.status_code
                    row["completed_at_monotonic"] = time.perf_counter()
                    row["duration_ms"] = (row["completed_at_monotonic"] - sent_at) * 1000
                    request_id = row.get("request_id")
                    if request_id:
                        request_events = evidence.event_rows(request_id)
                        terminal = any(item.get("event") in {"released", "canceled"}
                                       for item in request_events)
                        if row["outcome"] == "completed" and not evidence.event_overflow:
                            try:
                                terminal = await evidence.wait_for(
                                    lambda: any(item.get("event") in {"released", "canceled"}
                                                for item in evidence.event_rows(request_id)),
                                    request_deadline,
                                )
                            except asyncio.CancelledError:
                                record_cancelled()
                                raise
                            request_events = evidence.event_rows(request_id)
                        terminal_event = next((item for item in reversed(request_events)
                                               if item.get("event") in {"released", "canceled"}), None)
                        if (row["outcome"] == "completed" and not evidence.event_overflow
                                and not terminal):
                            row["outcome"] = "timeout"
                            row["error_code"] = "request_timeout"
                        elif (row["outcome"] == "completed" and terminal_event is not None
                              and (terminal_event.get("event") != "released"
                                   or terminal_event.get("outcome") != "completed")):
                            row["outcome"] = "failed"
                            row["error_code"] = terminal_event.get("error_code") or "manager_completion_failed"
                        reservation = next((item for item in request_events
                                            if item.get("event") == "queued"), None)
                        admitted_event = next((item for item in request_events
                                               if item.get("event") == "admitted"), None)
                        released_event = next((item for item in reversed(request_events)
                                               if item.get("event") == "released"), None)
                        if reservation is not None:
                            row["worker"] = reservation.get("worker")
                            row["generation"] = reservation.get("generation")
                        if admitted_event is not None:
                            row["admitted_at_monotonic"] = admitted_event.get("timestamp")
                        if released_event is not None:
                            row["released_at_monotonic"] = released_event.get("timestamp")
                        row["event_join_count"] = len(request_events)
                    evidence.add_request(row)
                    return row

                async def warmups():
                    phase[0] = "warmups"
                    rows = []
                    for model_name in ("small", "large"):
                        for _ in range(3):
                            rows.append(await completion("warmup", model_name))
                    summary["warmup_request_ids"] = [row.get("request_id") for row in rows]
                    summary["checks"]["warmups_valid"] = all(row["outcome"] == "completed" for row in rows)
                    checkpoint()
                    if not summary["checks"]["warmups_valid"]:
                        raise RuntimeError("warmup_completion_invalid")

                await warmups()
                if evidence.event_overflow or evidence.request_overflow:
                    summary["checks"]["evidence_within_bounds"] = False
                    checkpoint()
                    raise RuntimeError("evidence_bounds_exceeded")
                initial_snapshot = await inspect_snapshot("initial-D")
                initial_gpu_zero = catalog.hosts["local"].gpu_uuids[0]
                summary["checks"]["initial_D"] = (
                    manager.active_placement == "D"
                    and manager.active_worker_ids == {"small-0", "large-0"}
                    and all(manager.workers[worker_id].state == "ready"
                            and manager.workers[worker_id].engine.is_alive()
                            and manager.workers[worker_id].definition.cuda_device == 0
                            and manager.workers[worker_id].definition.gpu_uuid == initial_gpu_zero
                            and isinstance(retained[worker_id]["runtime_identity"], dict)
                            and retained[worker_id]["runtime_identity"].get("cuda_ordinal") == 0
                            and retained[worker_id]["runtime_identity"].get("gpu_uuid") == initial_gpu_zero
                            for worker_id in ("small-0", "large-0"))
                    and manager.workers["small-1"].state == "stopped"
                    and initial_snapshot["http"]["health"]["status"] == 200
                    and initial_snapshot["http"]["ready"]["status"] == 200
                )
                if not summary["checks"]["initial_D"]:
                    raise RuntimeError("initial_D_not_verified")

                phase[0] = "continuity"
                continuity_allowed = asyncio.Event()
                continuity_allowed.set()

                async def send_pair():
                    label = phase[0]
                    large_max_tokens = (DRAIN_CONTINUITY_MAX_TOKENS
                                        if label == "B-attribution-probe"
                                        else DEFAULT_MAX_TOKENS)
                    rows = await asyncio.gather(
                        completion(label, "small"),
                        completion(label, "large", max_tokens=large_max_tokens,
                                   min_tokens=large_max_tokens if label == "B-attribution-probe" else 0))
                    traffic_counter["pairs"] += 1
                    evidence.changed.set()
                    return rows

                async def traffic_loop():
                    while not stop_traffic.is_set():
                        await send_pair()
                        try:
                            await asyncio.wait_for(stop_traffic.wait(), 1)
                        except TimeoutError:
                            pass
                        if not stop_traffic.is_set():
                            await continuity_allowed.wait()

                traffic_task = asyncio.create_task(traffic_loop(), name="live-continuity-traffic")
                from .placement_executor import PlacementExecutor
                executor = PlacementExecutor(configs)
                adapter = app.state.placement_adapter
                loop = asyncio.get_running_loop()

                if scenario == "round-trip":
                    phase[0] = "D-to-B"
                    op_start = len(evidence.events)
                    add_started = time.perf_counter()
                    add_result = await executor.execute_live(
                        "B", adapter, operation_id="add-small-1",
                        deadline=min(experiment_deadline, loop.time() + 390))
                    add_terminal = time.perf_counter()
                    record_operation(add_result)
                    add_commit = next((row for row in evidence.events[op_start:]
                                       if row.get("event") == "placement_committed"
                                       and row.get("operation_id") == "add-small-1"), None)
                    add_window = _operation_window(
                        evidence, "add-small-1", add_started, add_terminal)
                    add_window["committed_at_monotonic"] = (
                        add_commit.get("timestamp") if add_commit else None)
                    summary["operation_windows"].append(add_window)
                    summary["checks"]["D_to_B_continuity"] = (
                        {MODEL_IDS["small"], MODEL_IDS["large"]}
                        <= set(add_window["completed_models"]))
                    if add_result.get("status") != "succeeded":
                        raise RuntimeError("addition_failed")
                    ready_events = [row for row in evidence.events[op_start:]
                                    if row.get("event") == "ready" and row.get("worker") == "small-1"]
                    commit_events = [row for row in evidence.events[op_start:]
                                     if row.get("event") == "placement_committed"
                                     and row.get("operation_id") == "add-small-1"]
                    added_generation = manager.workers["small-1"].generation
                    identity = manager.runtime_identity.get(("small-1", added_generation))
                    summary["worker_runtime_identity"][f"small-1:{added_generation}"] = identity
                    summary["checks"]["added_replica_ready"] = bool(ready_events and identity
                        and manager.workers["small-1"].definition.cuda_device == 1
                        and identity.get("gpu_uuid") == catalog.hosts["local"].gpu_uuids[1]
                        and identity.get("cuda_ordinal") == 0)
                    summary["checks"]["no_precommit_admission"] = bool(commit_events) and not any(
                        row.get("event") in {"queued", "admitted"}
                        and row.get("worker") == "small-1"
                        and ready_events[0]["timestamp"] <= row["timestamp"] < commit_events[0]["timestamp"]
                        for row in evidence.events[op_start:])
                    summary["observed_placements"].append(manager.active_placement)
                    summary["checks"]["B_membership"] = (
                        manager.active_placement == "B"
                        and manager.active_worker_ids == {"small-0", "small-1", "large-0"}
                        and manager.readiness()["ready"]
                    )
                    if not all(summary["checks"][key] for key in
                               ("added_replica_ready", "no_precommit_admission", "B_membership",
                                "D_to_B_continuity")):
                        raise RuntimeError("B_activation_observation_invalid")
                    phase[0] = "B-attribution-probe"
                    probe = {"request_id": None, "replica_task": None,
                             "drain_task": None, "large_request_id": None}
                    large_ready = asyncio.Event()
                    small_ready = asyncio.Event()
                    large_release = asyncio.Event()
                    small_release = asyncio.Event()

                    async def hold_probe(lease, request):
                        if (request.headers.get("x-live-placement-probe") == continuity_marker
                                and lease.request.model == MODEL_IDS["large"]
                                and probe["large_request_id"] is None):
                            probe["large_request_id"] = lease.request_id
                        if lease.request_id == probe["large_request_id"]:
                            ready, release = large_ready, large_release
                        elif (lease.request_id == probe["request_id"]
                              and lease.worker.definition.id == "small-1"):
                            ready, release = small_ready, small_release
                        else:
                            return
                        manager.emit("continuity_barrier_reached", request_id=lease.request_id,
                                     model=lease.request.model)
                        ready.set()
                        await release.wait()
                        manager.emit("continuity_barrier_released", request_id=lease.request_id,
                                     model=lease.request.model)

                    manager.completion_barrier = hold_probe
                    original_observer = manager.event_observer

                    async def drain_after_large():
                        removal = None
                        try:
                            async with asyncio.timeout_at(experiment_deadline):
                                await large_ready.wait()
                                await small_ready.wait()
                            removal = loop.create_task(executor.execute_live(
                                "D", adapter, operation_id="remove-small-1",
                                deadline=min(experiment_deadline, loop.time() + 210)))
                            removal.add_done_callback(lambda _task: evidence.changed.set())
                            settled = await evidence.wait_for(
                                lambda: removal.done() or any(
                                    row.get("request_id") == probe["large_request_id"]
                                    for row in evidence.requests), experiment_deadline)
                            if not settled:
                                raise TimeoutError("large request did not settle during drain")
                            small_release.set()
                            return await removal
                        finally:
                            large_release.set()
                            small_release.set()
                            if removal is not None and not removal.done():
                                removal.cancel()
                                await asyncio.gather(removal, return_exceptions=True)

                    def observe_probe(event):
                        original_observer(event)
                        if (event.get("event") == "placement_drain_started"
                                and event.get("operation_id") == "remove-small-1"):
                            large_release.set()
                        if event.get("model") != MODEL_IDS["small"]:
                            return
                        selected_worker = event.get("worker")
                        if (event.get("event") == "queued" and selected_worker == "small-0"
                                and probe["replica_task"] is None):
                            continuity_allowed.clear()
                            # The selected primary is now in-flight. One additional request makes
                            # least-inflight prefer small-1 without changing the routing policy.
                            probe["replica_task"] = loop.create_task(
                                completion("B-attribution-probe", "small"),
                                name="live-placement-replica-attribution")
                        elif (event.get("event") == "queued" and selected_worker == "small-1"
                              and probe["request_id"] is None):
                            probe["request_id"] = event.get("request_id")
                        elif (event.get("event") == "admitted" and selected_worker == "small-1"
                              and event.get("request_id") == probe["request_id"]
                              and probe["drain_task"] is None):
                            phase[0] = "B-to-D-drain-overlap"
                            probe["drain_task"] = loop.create_task(
                                drain_after_large(), name="live-placement-drain")

                    manager.event_observer = observe_probe
                    first_pair = traffic_counter["pairs"]
                    try:
                        for target_pair in range(first_pair + 1, first_pair + 9):
                            await evidence.wait_for(
                                lambda: probe["drain_task"] is not None
                                or (probe["replica_task"] is not None
                                    and probe["replica_task"].done())
                                or traffic_counter["pairs"] >= target_pair,
                                experiment_deadline)
                            if probe["drain_task"] is not None:
                                break
                            if (probe["replica_task"] is not None
                                    and probe["replica_task"].done()):
                                break
                    finally:
                        if probe["drain_task"] is None:
                            large_release.set()
                            small_release.set()
                            manager.event_observer = original_observer
                    try:
                        if probe["drain_task"] is None:
                            # Preserve cleanup and return to D, but fail the required overlap check.
                            remove_result = await executor.execute_live(
                                "D", adapter, operation_id="remove-small-1",
                                deadline=min(experiment_deadline, loop.time() + 210))
                        else:
                            remove_result = await probe["drain_task"]
                    finally:
                        large_release.set()
                        small_release.set()
                        manager.event_observer = original_observer
                        manager.completion_barrier = None
                    remove_terminal = time.perf_counter()
                    record_operation(remove_result)
                    summary["checks"]["removal_succeeded"] = remove_result.get("status") == "succeeded"
                    try:
                        if probe["replica_task"] is not None:
                            await probe["replica_task"]
                    finally:
                        continuity_allowed.set()
                    summary["observed_placements"].append(manager.active_placement)
                    drain_start = next((row for row in evidence.events
                                        if row.get("event") == "placement_drain_started"
                                        and row.get("operation_id") == "remove-small-1"), None)
                    admitted = next((row for row in evidence.events
                        if row.get("event") == "admitted"
                        and row.get("worker") == "small-1"
                        and row.get("request_id") == probe["request_id"]), None)
                    overlap_release = next((row for row in evidence.events
                        if row.get("event") == "released"
                        and row.get("request_id") == probe["request_id"]), None)
                    drain_terminal = remove_terminal
                    large_drain = next((row for row in evidence.requests
                        if probe["large_request_id"] is not None
                        and row.get("request_id") == probe["large_request_id"]), None)
                    small_drain = next((row for row in evidence.requests
                        if row.get("request_id") == probe["request_id"]), None)
                    if drain_start:
                        drain_models = set()
                        if (small_drain and small_drain.get("outcome") == "completed"
                                and drain_start["timestamp"]
                                <= small_drain.get("http_eof_at_monotonic", 0)
                                <= drain_terminal
                                and drain_start["timestamp"]
                                <= small_drain.get("released_at_monotonic", 0)
                                <= drain_terminal):
                            drain_models.add(MODEL_IDS["small"])
                        if (large_drain and large_drain.get("outcome") == "completed"
                                and large_drain.get("admitted_at_monotonic", 0) < drain_start["timestamp"]
                                and drain_start["timestamp"] <= large_drain.get("http_eof_at_monotonic", 0)
                                <= drain_terminal
                                and drain_start["timestamp"] <= large_drain.get("released_at_monotonic", 0)
                                <= drain_terminal):
                            drain_models.add(MODEL_IDS["large"])
                        summary["operation_windows"].append({
                            "operation_id": "remove-small-1",
                            "started_at_monotonic": drain_start["timestamp"],
                            "terminal_at_monotonic": drain_terminal,
                            "request_ids": [request_id for request_id in
                                (probe["request_id"], large_drain.get("request_id") if large_drain else None)
                                if request_id],
                            "completed_models": sorted(drain_models),
                        })
                    large_barrier = next((row for row in evidence.events
                        if row.get("event") == "continuity_barrier_reached"
                        and row.get("request_id") == probe["large_request_id"]), None)
                    small_barrier = next((row for row in evidence.events
                        if row.get("event") == "continuity_barrier_reached"
                        and row.get("request_id") == probe["request_id"]), None)
                    small_unblocked = next((row for row in evidence.events
                        if row.get("event") == "continuity_barrier_released"
                        and row.get("request_id") == probe["request_id"]), None)
                    large_unblocked = next((row for row in evidence.events
                        if row.get("event") == "continuity_barrier_released"
                        and row.get("request_id") == probe["large_request_id"]), None)
                    summary["checks"]["B_to_D_large_continuity"] = bool(
                        drain_start and large_drain and MODEL_IDS["large"] in drain_models
                        and large_drain.get("phase") == "B-attribution-probe"
                        and large_drain.get("requested_min_tokens") == DRAIN_CONTINUITY_MAX_TOKENS
                        and large_drain.get("requested_max_tokens") == DRAIN_CONTINUITY_MAX_TOKENS
                        and large_barrier and large_unblocked and small_unblocked
                        and large_barrier["timestamp"] < drain_start["timestamp"]
                        <= large_unblocked["timestamp"]
                        < large_drain.get("released_at_monotonic", 0)
                        < small_unblocked["timestamp"]
                        and large_drain.get("http_eof_at_monotonic", 0)
                        < small_unblocked["timestamp"])
                    summary["checks"]["drain_overlap_completed"] = bool(
                        admitted and drain_start and overlap_release
                        and small_barrier and small_unblocked
                        and admitted["timestamp"] < small_barrier["timestamp"]
                        < drain_start["timestamp"] <= small_unblocked["timestamp"]
                        < overlap_release["timestamp"]
                        and drain_start.get("pins", 0) > 0
                        and overlap_release.get("timestamp", 0) > drain_start["timestamp"]
                        and overlap_release.get("timestamp", 0) < drain_terminal
                        and overlap_release.get("outcome") == "completed"
                        and any(row.get("request_id") == probe["request_id"]
                                and row.get("worker") == "small-1"
                                and row.get("outcome") == "completed"
                                and type(row.get("http_eof_at_monotonic")) in (int, float)
                                and drain_start["timestamp"] <= row["http_eof_at_monotonic"]
                                <= drain_terminal
                                for row in evidence.requests))
                    summary["checks"]["no_admission_after_drain"] = bool(drain_start) and not any(
                        row.get("event") == "admitted"
                        and row.get("worker") == "small-1"
                        and row.get("timestamp", 0) > drain_start["timestamp"]
                        for row in evidence.events)
                    summary["checks"]["added_replica_served"] = any(
                        row.get("worker") == "small-1" and row.get("outcome") == "completed"
                        and row.get("phase") == "B-attribution-probe" for row in evidence.requests)
                    lifecycle_after_drain = manager.lifecycle.snapshot()["workers"]["small-1"]
                    summary["checks"]["added_generation_retired_once"] = (
                        added_generation + 1 == manager.workers["small-1"].generation
                        and list(lifecycle_after_drain["retired_generations"]).count(added_generation) == 1
                        and lifecycle_after_drain["pins"] == 0
                    )
                    summary["checks"]["retained_identities"] = all(
                        manager.workers[key].generation == value["generation"]
                        and manager.runtime_identity.get((key, value["generation"]))
                        == value["runtime_identity"]
                        for key, value in retained.items())
                else:
                    phase[0] = "D-to-B-compensation"
                    injected = {"value": False, "operation_id": "inject-add-small-1"}
                    compensation_started = time.perf_counter()
                    original_commit = manager.commit_placement

                    class ActivationFailureInjected(RuntimeError):
                        pass

                    async def fail_activation(target, worker_ids, **kwargs):
                        if (target != "B" or "small-1" not in set(worker_ids)
                                or manager.workers["small-1"].state != "ready"
                                or ("small-1", manager.workers["small-1"].generation)
                                not in manager.runtime_identity):
                            raise RuntimeError("activation_injection_precondition_failed")
                        generation = manager.workers["small-1"].generation
                        summary["worker_runtime_identity"][f"small-1:{generation}"] = (
                            manager.runtime_identity[("small-1", generation)])
                        continuity_deadline = min(
                            experiment_deadline, asyncio.get_running_loop().time() + REQUEST_TIMEOUT_S)

                        def retained_pair_completed():
                            window = _operation_window(
                                evidence, injected["operation_id"], compensation_started,
                                time.perf_counter())
                            return {MODEL_IDS["small"], MODEL_IDS["large"]} <= set(
                                window["completed_models"])

                        await evidence.wait_for(retained_pair_completed, continuity_deadline)
                        injected["value"] = True
                        evidence.observe_event({
                            "timestamp": time.perf_counter(), "event": "activation_failure_injected",
                            "worker": "small-1", "generation": manager.workers["small-1"].generation,
                            "operation_id": kwargs.get("operation_id"), "phase": "post_readiness_precommit",
                        })
                        checkpoint()
                        raise ActivationFailureInjected("operator-selected activation failure")

                    manager.commit_placement = fail_activation
                    try:
                        compensation = await executor.execute_live(
                            "B", adapter, operation_id=injected["operation_id"],
                            deadline=min(experiment_deadline, loop.time() + 390))
                    finally:
                        manager.commit_placement = original_commit
                    compensation_terminal = time.perf_counter()
                    record_operation(compensation)
                    injection_event = next((row for row in evidence.events
                        if row.get("event") == "activation_failure_injected"
                        and row.get("operation_id") == injected["operation_id"]), None)
                    compensation_window = _operation_window(
                        evidence, injected["operation_id"], compensation_started,
                        compensation_terminal,
                        before=injection_event.get("timestamp") if injection_event
                        else compensation_terminal)
                    summary["operation_windows"].append(compensation_window)
                    summary["checks"]["compensation_continuity"] = (
                        {MODEL_IDS["small"], MODEL_IDS["large"]}
                        <= set(compensation_window["completed_models"]))
                    journal = json.loads(adapter._journal.read_text(encoding="utf-8"))
                    added_generation = int(journal["generation"])
                    lifecycle_after = manager.lifecycle.snapshot()["workers"]["small-1"]
                    summary["checks"]["failure_injected_after_readiness"] = injected["value"]
                    summary["checks"]["activation_not_committed"] = (
                        "inject-add-small-1" not in manager.placement_receipts
                        and manager.active_placement == "D"
                        and not any(row.get("event") == "placement_committed"
                                    and row.get("operation_id") == "inject-add-small-1"
                                    for row in evidence.events))
                    summary["checks"]["executor_rolled_back"] = compensation.get("status") == "rolled_back"
                    summary["checks"]["journal_rolled_back"] = (
                        journal.get("phase") == "rolled_back"
                        and journal.get("operation_id") == "inject-add-small-1"
                        and not adapter._interrupted)
                    summary["checks"]["fresh_D_after_compensation"] = await adapter._target_is_fresh("D", {})
                    summary["checks"]["added_replica_never_served"] = not any(
                        row.get("worker") == "small-1" and row.get("outcome") == "completed"
                        for row in evidence.requests)
                    summary["checks"]["added_generation_retired_once"] = (
                        manager.workers["small-1"].generation == added_generation + 1
                        and list(lifecycle_after["retired_generations"]).count(added_generation) == 1
                        and lifecycle_after["pins"] == 0
                    )
                    summary["checks"]["retained_identities"] = all(
                        manager.workers[key].generation == value["generation"]
                        and manager.runtime_identity.get((key, value["generation"]))
                        == value["runtime_identity"]
                        for key, value in retained.items())

                phase[0] = "restored-D"
                stop_traffic.set()
                if traffic_task is not None:
                    await traffic_task
                    traffic_task = None
                await inspect_snapshot("restored-D")
                summary["checks"]["restored_D"] = (
                    manager.active_placement == "D"
                    and manager.active_worker_ids == {"small-0", "large-0"}
                    and manager.readiness()["ready"]
                    and manager.workers["small-1"].state == "stopped")
                # Complete one post-transition request for each model before stopping traffic.
                await asyncio.gather(completion("restored-D", "small"),
                                     completion("restored-D", "large"))
                summary["checks"]["all_requests_valid"] = all(
                    row["outcome"] == "completed"
                    and isinstance(row.get("request_id"), str)
                    and row.get("worker") in manager.workers
                    and type(row.get("generation")) is int
                    and row.get("event_join_count", 0) >= 3
                    for row in evidence.requests)
                summary["checks"]["evidence_within_bounds"] = not (
                    evidence.event_overflow or evidence.request_overflow)
                pre_cleanup_checks = REQUIRED_CHECKS[scenario] - {"cleanup_complete"}
                if not all(summary["checks"].get(name) is True for name in pre_cleanup_checks):
                    raise RuntimeError("scenario_acceptance_checks_failed")
                summary["status"] = "pending"
    except BaseException as error:
        if isinstance(error, asyncio.CancelledError):
            summary["status"] = "incomplete"
            summary["failure"] = {
                "code": "child_cancelled", "type": type(error).__name__, "phase": phase[0],
            }
            raise
        summary["status"] = "incomplete"
        summary["failure"] = {
            "code": _failure_code(error), "type": type(error).__name__, "phase": phase[0],
        }
    finally:
        cleanup_cancelled = None
        stop_traffic.set()
        if manager is not None:
            manager.event_observer = None
        if traffic_task is not None:
            traffic_task.cancel()
            try:
                await asyncio.gather(traffic_task, return_exceptions=True)
            except asyncio.CancelledError as error:
                cleanup_cancelled = error
        server.should_exit = True
        try:
            await asyncio.wait_for(serving, 58)
            if manager is None:
                raise RuntimeError("manager_unavailable_for_cleanup_proof")
            lifecycle = manager.lifecycle.snapshot()
            quarantined = sorted(worker_id for worker_id, row in lifecycle["workers"].items()
                                 if row.get("quarantined") is True)
            cleanup_failed = sorted(worker_id for worker_id, worker in manager.workers.items()
                                    if worker.state == "cleanup_failed")
            summary["cleanup"] = {
                "status": "complete" if not manager.cleanup_pending
                    and manager.lifecycle._lock_file is None else "unknown",
                "manager_cleanup_pending": manager.cleanup_pending,
                "lifecycle_owner": lifecycle.get("owner"),
                "lifecycle_pins": sum(row.get("pins", 0) for row in lifecycle["workers"].values()),
                "worker_states": {key: row.get("state") for key, row in lifecycle["workers"].items()},
                "worker_runtime_identity": summary["worker_runtime_identity"],
                "gateway_process_group": os.getpgrp(),
                "worker_process_groups": sorted({identity.get("pgid")
                    for identity in summary["worker_runtime_identity"].values()
                    if isinstance(identity, dict) and type(identity.get("pgid")) is int}),
                "lifecycle_lock_released": manager.lifecycle._lock_file is None,
                "quarantined_workers": quarantined,
                "cleanup_failed_workers": cleanup_failed,
                "cleanup_error": type(manager.cleanup_error).__name__ if manager.cleanup_error else None,
            }
            summary["checks"]["cleanup_complete"] = (
                summary["cleanup"]["status"] == "complete"
                and summary["cleanup"]["lifecycle_pins"] == 0
                and summary["cleanup"]["lifecycle_lock_released"] is True
                and summary["cleanup"]["lifecycle_owner"] is None
                and not quarantined and not cleanup_failed
                and all(state in {"stopped", "unavailable"}
                        for state in summary["cleanup"]["worker_states"].values())
            )
        except BaseException as error:
            summary["cleanup"] = {"status": "unknown", "error_type": type(error).__name__}
            summary["checks"]["cleanup_complete"] = False
            if isinstance(error, asyncio.CancelledError):
                cleanup_cancelled = error
        if checkpoint_task is not None:
            checkpoint_task.cancel()
            try:
                checkpoint_result = await asyncio.gather(checkpoint_task, return_exceptions=True)
            except asyncio.CancelledError as error:
                cleanup_cancelled = error
                checkpoint_result = []
            if any(isinstance(result, Exception) for result in checkpoint_result):
                summary["status"] = "incomplete"
                summary["failure"] = {"code": "evidence_persistence_failed", "type": "OSError"}
        summary["request_rows"] = evidence.requests
        summary["event_rows"] = evidence.events
        summary["evidence_bounds"].update(
            request_overflow=evidence.request_overflow, event_overflow=evidence.event_overflow,
            request_count=len(evidence.requests), event_count=len(evidence.events))
        if summary.get("status") == "pending" and not summary["checks"].get("cleanup_complete"):
            summary["status"] = "incomplete"
        if summary.get("status") == "pending" and not all(
                summary["checks"].get(name) is True for name in REQUIRED_CHECKS[scenario]):
            summary["status"] = "incomplete"
            summary["failure"] = {
                "code": "scenario_acceptance_checks_failed", "type": "RuntimeError",
                "phase": "cleanup",
            }
        if cleanup_cancelled is not None:
            summary["status"] = "incomplete"
            summary["failure"] = {"code": "child_cancelled", "type": "CancelledError", "phase": "cleanup"}
        try:
            checkpoint()
        except BaseException:
            summary["status"] = "incomplete"
            summary["failure"] = {"code": "evidence_persistence_failed", "type": "OSError"}
        if cleanup_cancelled is not None:
            raise cleanup_cancelled
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-b", required=True)
    parser.add_argument("--config-d", required=True)
    parser.add_argument("--scenario", choices=["round-trip", "compensation"], default="round-trip")
    parser.add_argument("--budget", type=int, default=1568)
    parser.add_argument("--output")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    configs = {"B": load_config(args.config_b), "D": load_config(args.config_d)}
    _, _, packet = preflight(configs, args.scenario, args.budget)
    if args.preflight:
        print(json.dumps(packet, indent=2))
        return
    if not args.output:
        parser.error("--output is required for execution.")
    result = asyncio.run(experiment(configs, args.scenario, args.budget, args.output))
    print(json.dumps({"scenario": args.scenario, "status": result["status"]}))
    if result["status"] != "pending":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
