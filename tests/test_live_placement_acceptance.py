"""Real TCP acceptance tests for the live-placement experiment runner."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from src.live_placement_adapter import catalog_config, LivePlacementAdapter
from src.live_placement_experiment import (
    DRAIN_CONTINUITY_MAX_TOKENS,
    Evidence,
    _request_finished_in_window,
    experiment,
    validate_public_completion,
)
from src.serving_config import load_config
from src.worker_manager import MultiWorkerManager
from src.vllm_engine import HIGH_MODEL, LOW_MODEL


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "live_placement_worker.py"
GPU_ROWS = {
    "name": "Tesla T4", "telemetry": "available",
    "memory_total_bytes": 1_000_000_000, "memory_used_bytes": 100_000_000,
}


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class CpuEngine:
    fixture_processes = {}
    fixture_revisions = {}
    fixture_environments = {}
    fixture_owned_processes = []

    def __init__(self, definition):
        self.definition = definition
        self.base_url = definition.endpoint
        self.model = None
        self.alive = False

    def is_alive(self):
        process = self.fixture_processes.get(self.definition.id)
        return self.alive and process is not None and process.poll() is None

    async def start(self, model):
        endpoint = self.definition.endpoint
        process = subprocess.Popen(
            [sys.executable, str(FIXTURE), str(int(endpoint.rsplit(":", 1)[1]))],
            cwd=ROOT, env=self.fixture_environments[self.definition.id],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True)
        self.fixture_processes[self.definition.id] = process
        self.fixture_owned_processes.append(process)
        async with asyncio.timeout(5), httpx.AsyncClient(trust_env=False, timeout=0.5) as client:
            while True:
                try:
                    health = await client.get(endpoint + "/health")
                    models = await client.get(endpoint + "/v1/models")
                    if health.status_code == 200 and models.json()["data"][0]["id"] == model:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.02)
        self.model = model
        self.alive = True

    async def stop(self):
        process = self.fixture_processes.get(self.definition.id)
        if process is not None:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                await asyncio.to_thread(process.wait, 3)
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError("CPU worker process group survived retirement")
        self.model = None
        self.alive = False

    def runtime_evidence(self, worker, generation):
        process = self.fixture_processes[worker.id]
        return {
            "worker_id": worker.id, "revision": self.fixture_revisions[worker.model],
            "nonce": f"cpu-fixture-{worker.id}-{generation}",
            "gpu_uuid": worker.gpu_uuid, "cuda_ordinal": 0,
            "visible_device_count": 1, "pid": process.pid, "ppid": os.getpid(),
            "pgid": process.pid, "start_ticks": 1, "source": "cpu_fixture",
            "process_ancestry": [{"pid": process.pid, "ppid": os.getpid(), "pgid": process.pid}],
        }

    async def prepare(self, model, messages, max_tokens):
        return {
            "prompt_tokens": 1, "prompt_token_ids": [1], "eos_token_ids": [2],
            "formatted_prompt_sha256": "0" * 64, "chat_template_sha256": "1" * 64,
        }


class LivePlacementAcceptanceTests(unittest.IsolatedAsyncioTestCase):
    def test_operation_window_requires_admission_release_and_eof_inside_bounds(self):
        row = {
            "outcome": "completed", "model": LOW_MODEL, "worker": "small-0",
            "admitted_at_monotonic": 11.0, "released_at_monotonic": 12.0,
            "http_eof_at_monotonic": 13.0,
        }
        self.assertTrue(_request_finished_in_window(row, 10.0, 13.0, model=LOW_MODEL))
        self.assertTrue(_request_finished_in_window(
            dict(row, released_at_monotonic=13.0, http_eof_at_monotonic=12.0),
            10.0, 13.0, model=LOW_MODEL))
        self.assertFalse(_request_finished_in_window(
            dict(row, released_at_monotonic=10.5), 10.0, 13.0, model=LOW_MODEL))
        self.assertFalse(_request_finished_in_window(row, 12.0, 13.0))
        self.assertFalse(_request_finished_in_window(row, 10.0, 12.5))
        self.assertFalse(_request_finished_in_window(row, 10.0, 13.0, model=HIGH_MODEL))
        invalid = dict(row, outcome="timeout")
        self.assertFalse(_request_finished_in_window(invalid, 10.0, 13.0))

    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="live-placement-acceptance-")
        self.root = Path(self.temporary.name)
        os.chmod(self.root, 0o700)
        self.probe_pending = self.root / "probe-pending"
        self.probe_release = self.root / "probe-release"
        self.mode_file = self.root / "response-mode"
        self.mode_file.write_text("valid", encoding="utf-8")
        self.event_files = {}
        self.workers = []
        self.configs = self._configure_controlled_workers()

    async def asyncTearDown(self):
        try:
            for process in self.workers:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=3)
                with self.assertRaises(ProcessLookupError):
                    os.killpg(process.pid, 0)
        finally:
            self.temporary.cleanup()

    def _configure_controlled_workers(self):
        configs = {key: load_config(ROOT / f"configs/serving-{key.lower()}.json")
                   for key in ("B", "D")}
        endpoints = {}
        for config in configs.values():
            for worker in config.workers:
                endpoints.setdefault(worker.id, f"http://127.0.0.1:{free_port()}")
        fixture_tokens = {worker_id: f"fixture-service-token-{worker_id}"
                          for worker_id in endpoints}
        self.fixture_processes = {}
        self.fixture_environments = {}
        for worker_id, endpoint in endpoints.items():
            config = next(config for config in configs.values()
                          if any(row.id == worker_id for row in config.workers))
            worker = next(row for row in config.workers if row.id == worker_id)
            event_file = self.root / f"{worker_id}.jsonl"
            token_file = self.root / f"{worker_id}.token"
            token_file.write_text(fixture_tokens[worker_id], encoding="utf-8")
            token_file.chmod(0o600)
            mode_file = self.root / f"{worker_id}.mode"
            mode_file.write_text("valid", encoding="utf-8")
            env = dict(os.environ)
            env.update({
                "FIXTURE_WORKER_ID": worker_id, "FIXTURE_MODEL": worker.model,
                "FIXTURE_TOKEN_FILE": str(token_file), "FIXTURE_EVENT_FILE": str(event_file),
                "FIXTURE_MODE_FILE": str(self.mode_file if worker_id == "large-0" else mode_file),
                "FIXTURE_PROBE_PENDING": str(self.probe_pending),
                "FIXTURE_PROBE_RELEASE": str(self.probe_release),
            })
            self.fixture_environments[worker_id] = env
            self.event_files[worker_id] = event_file
        rewritten = {}
        for name, config in configs.items():
            workers = tuple(replace(worker, endpoint=endpoints[worker.id]) for worker in config.workers)
            rewritten[name] = replace(config, workers=workers)
        self.fixture_tokens = fixture_tokens
        return rewritten

    async def run_experiment(self, scenario, mode="valid", *, identity_fault=None):
        self.fixture_processes = {}
        self.mode_file.write_text(mode, encoding="utf-8")
        transition_models = set()
        transition_pair_ready = asyncio.Event()
        commit_window_started = {"value": None}
        collector_ref = [None]
        late_task = None
        catalog, _ = catalog_config(self.configs, "D")
        order = [worker.id for worker in catalog.workers]
        credentials = [self.fixture_tokens[worker_id] for worker_id in order]
        tokens = iter([*credentials, "fixture-public-api-token"])
        actual_create_app = __import__("src.model_router", fromlist=["create_app"]).create_app
        real_adapter_init = LivePlacementAdapter.__init__
        real_verify = MultiWorkerManager._verify_replica_identity
        CpuEngine.fixture_processes = self.fixture_processes
        CpuEngine.fixture_environments = self.fixture_environments
        CpuEngine.fixture_owned_processes = self.workers
        CpuEngine.fixture_revisions = {
            model.id: model.revision for model in self.configs["D"].models.values()}

        def verify_with_fault(manager, worker, generation, evidence_launch, verifier=None):
            real_verify(manager, worker, generation, evidence_launch, verifier)
            if worker.definition.id == "small-0" and identity_fault:
                identity = manager.runtime_identity[(worker.definition.id, generation)]
                if identity_fault == "missing":
                    del manager.runtime_identity[(worker.definition.id, generation)]
                elif identity_fault == "ordinal":
                    identity["cuda_ordinal"] = 1
                else:
                    identity["gpu_uuid"] = self.configs["D"].hosts["local"].gpu_uuids[1]

        def create_with_cpu_engines(**kwargs):
            app = actual_create_app(worker_engine_factory=CpuEngine, **kwargs)
            if mode == "duplicate_key":
                from starlette.responses import Response

                @app.middleware("http")
                async def duplicate_public_key(request, call_next):
                    response = await call_next(request)
                    if request.url.path != "/v1/chat/completions" or response.status_code != 200:
                        return response
                    body = b"".join([chunk async for chunk in response.body_iterator])
                    body = body.replace(b'"model":', b'"model":"duplicate","model":', 1)
                    headers = {key: value for key, value in response.headers.items()
                               if key.lower() != "content-length"}
                    return Response(body, status_code=200, headers=headers)
            return app

        original_add_request = Evidence.add_request

        def observe_transition_request(collector, row):
            collector_ref[0] = collector
            original_add_request(collector, row)
            if (commit_window_started["value"] is not None
                    and row.get("outcome") == "completed"
                    and row.get("admitted_at_monotonic", 0) >= commit_window_started["value"]):
                transition_models.add(row.get("model"))
                if transition_models >= {LOW_MODEL, HIGH_MODEL}:
                    transition_pair_ready.set()

        original_commit = MultiWorkerManager.commit_placement

        async def commit_after_tcp_continuity(manager, target, worker_ids, **commit_kwargs):
            nonlocal late_task
            adding = commit_kwargs.get("operation_id") == "add-small-1"
            if adding and mode in {"valid", "late_pair"}:
                commit_window_started["value"] = time.perf_counter()
                transition_models.clear()
                transition_pair_ready.clear()
                await asyncio.wait_for(transition_pair_ready.wait(), 15)
            result = await original_commit(manager, target, worker_ids, **commit_kwargs)
            if adding and mode == "late_pair":
                async def send_late():
                    async with asyncio.timeout(20):
                        while collector_ref[0] is None or collector_ref[0].phase() != "B-attribution-probe":
                            await asyncio.sleep(0.001)
                        async with httpx.AsyncClient(trust_env=False,
                                headers={"authorization": "Bearer fixture-public-api-token"}) as client:
                            response = await client.post(
                                f"http://127.0.0.1:{self.gateway_port}/v1/chat/completions",
                                json={"model": HIGH_MODEL, "messages": [{"role": "user", "content": "Say hello"}],
                                      "max_tokens": 64, "min_tokens": 64,
                                      "temperature": 0, "top_p": 1, "stream": False})
                        self.late_request_id = response.headers["x-request-id"]
                        self.assertEqual(response.status_code, 200)
                late_task = asyncio.create_task(send_late())
            return result

        def adapter_with_fixture_identity(instance, manager, configs, **kwargs):
            kwargs["runtime_evidence_verifier"] = lambda worker, generation: (
                CpuEngine(worker).runtime_evidence(worker, generation))
            real_adapter_init(instance, manager, configs, **kwargs)

        port = free_port()
        self.gateway_port = port
        output = self.root / f"run-{scenario}-{mode}"
        with patch("src.live_placement_experiment.create_app", side_effect=create_with_cpu_engines), \
             patch("src.live_placement_adapter.LivePlacementAdapter.__init__", new=adapter_with_fixture_identity), \
             patch("src.live_placement_adapter.sys.platform", "linux"), \
             patch.object(MultiWorkerManager, "_nvml_sample", lambda _manager, _uuid: dict(GPU_ROWS)), \
             patch.object(MultiWorkerManager, "commit_placement", new=commit_after_tcp_continuity), \
             patch.object(MultiWorkerManager, "_verify_replica_identity", new=verify_with_fault), \
             patch.object(Evidence, "add_request", new=observe_transition_request), \
             patch("src.live_placement_experiment.secrets.token_urlsafe", side_effect=lambda _size: next(tokens)), \
             patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / f"state-{scenario}-{mode}"),
                                      "ROUTING_BACKEND": "python"}):
            async with asyncio.timeout(120):
                result = await experiment(self.configs, scenario, 1568, output,
                                          host="127.0.0.1", port=port)
                if late_task is not None:
                    await late_task
            if result["checks"].get("cleanup_complete") is True:
                owned = {process.pid: process for process in self.workers}
                for identity in result["worker_runtime_identity"].values():
                    if isinstance(identity, dict):
                        pgid = identity["pgid"]
                        self.assertIn(pgid, owned)
                        self.assertIsNotNone(owned[pgid].poll())
                        with self.assertRaises(ProcessLookupError):
                            os.killpg(pgid, 0)
            return result

    def assert_added_worker_retired(self, summary):
        process = self.fixture_processes["small-1"]
        ready = next(row for row in summary["event_rows"]
                     if row.get("event") == "ready" and row.get("worker") == "small-1")
        generation = ready["generation"]
        identity = summary["worker_runtime_identity"][f"small-1:{generation}"]
        self.assertEqual(identity["pid"], process.pid)
        self.assertEqual(identity["pgid"], process.pid)
        retirement = next(row for row in summary["snapshots"]
                          if row.get("operation_id") in ("remove-small-1", "inject-add-small-1"))
        worker = retirement["lifecycle"]["workers"]["small-1"]
        self.assertEqual(worker["generation"], generation + 1)
        self.assertEqual(worker["retired_generations"].count(generation), 1)
        self.assertEqual(worker["state"], "stopped")
        self.assertEqual(worker["pins"], 0)
        self.assertIsNotNone(process.poll())
        with self.assertRaises(ProcessLookupError):
            os.killpg(process.pid, 0)

    async def test_real_tcp_round_trip_has_request_attributed_drain_barrier(self):
        original = Evidence.observe_event
        responses = []

        def capture_completion(*args, **kwargs):
            completion, usage = validate_public_completion(*args, **kwargs)
            if kwargs.get("min_tokens"):
                responses.append(completion)
            return completion, usage

        def record_barriers(collector, row):
            original(collector, row)
            if (row.get("event") == "queued" and row.get("worker") == "small-0"
                    and collector.phase() == "B-attribution-probe"):
                self.probe_pending.write_text("1", encoding="ascii")
            if (row.get("event") == "queued" and row.get("worker") == "small-1"
                    and collector.phase() == "B-attribution-probe"):
                self.probe_release.write_text("1", encoding="ascii")

        with patch.object(Evidence, "observe_event", new=record_barriers), \
             patch("src.live_placement_experiment.validate_public_completion",
                   new=capture_completion):
            summary = await self.run_experiment("round-trip")
        self.assertEqual(summary["status"], "pending", json.dumps({
            "failure": summary.get("failure"), "checks": summary.get("checks"),
            "operations": summary.get("operations"),
            "operation_windows": summary.get("operation_windows"),
            "request_rows": [{key: row.get(key) for key in (
                "phase", "model", "worker", "outcome", "admitted_at_monotonic",
                "http_eof_at_monotonic", "released_at_monotonic")}
                for row in summary.get("request_rows", [])[-8:]],
        }, sort_keys=True))
        self.assertTrue(all(value is True for value in summary["checks"].values()), summary["checks"])
        self.assertTrue(summary["checks"]["drain_overlap_completed"])
        self.assertTrue(summary["checks"]["D_to_B_continuity"])
        self.assertTrue(summary["checks"]["B_to_D_large_continuity"])
        self.assertTrue(summary["checks"]["added_replica_served"])
        self.assert_added_worker_retired(summary)
        drain_window = next(row for row in summary["operation_windows"]
                            if row.get("operation_id") == "remove-small-1")
        self.assertEqual(set(drain_window["completed_models"]), {LOW_MODEL, HIGH_MODEL})
        drain_started = drain_window["started_at_monotonic"]
        drain_large = [row for row in summary["request_rows"]
                       if row.get("request_id") in drain_window["request_ids"]
                       and row.get("model") == HIGH_MODEL]
        self.assertEqual(len(drain_large), 1)
        self.assertLess(drain_large[0]["admitted_at_monotonic"], drain_started)
        self.assertGreaterEqual(drain_large[0]["http_eof_at_monotonic"], drain_started)
        worker_completions = [json.loads(line) for path in self.event_files.values() if path.exists()
                              for line in path.read_text(encoding="utf-8").splitlines()]
        drain_payload = next(row for row in worker_completions
                             if row.get("kind") == "completion"
                             and row.get("request_id") == drain_large[0]["request_id"])
        self.assertEqual(drain_payload["max_tokens"], DRAIN_CONTINUITY_MAX_TOKENS)
        self.assertEqual(drain_payload["min_tokens"], DRAIN_CONTINUITY_MAX_TOKENS)
        self.assertGreaterEqual(drain_large[0]["usage"]["completion_tokens"], 64)
        self.assertEqual(len(responses), 1)
        choice = responses[0]["choices"][0]
        self.assertEqual(len(choice["token_ids"]), 64)
        self.assertEqual(len(choice["message"]["content"].split()), 64)
        self.assertEqual(responses[0]["usage"]["completion_tokens"], len(choice["token_ids"]))
        self.assertEqual(drain_large[0]["requested_min_tokens"], DRAIN_CONTINUITY_MAX_TOKENS)
        self.assertEqual(drain_large[0]["requested_max_tokens"], DRAIN_CONTINUITY_MAX_TOKENS)
        small_request = next(row for row in summary["request_rows"]
                             if row.get("worker") == "small-1"
                             and row.get("request_id") in drain_window["request_ids"])
        small_barrier = next(row for row in summary["event_rows"]
                             if row.get("event") == "continuity_barrier_reached"
                             and row.get("request_id") == small_request["request_id"])
        small_unblocked = next(row for row in summary["event_rows"]
                               if row.get("event") == "continuity_barrier_released"
                               and row.get("request_id") == small_request["request_id"])
        self.assertLess(small_request["admitted_at_monotonic"], small_barrier["timestamp"])
        self.assertLess(small_barrier["timestamp"], drain_started)
        self.assertLessEqual(drain_started, small_unblocked["timestamp"])
        self.assertLess(small_unblocked["timestamp"], small_request["released_at_monotonic"])
        self.assertLess(drain_large[0]["released_at_monotonic"], small_unblocked["timestamp"])
        self.assertLess(drain_large[0]["http_eof_at_monotonic"], small_unblocked["timestamp"])
        self.assertLess(drain_large[0]["released_at_monotonic"],
                        drain_window["terminal_at_monotonic"])
        self.assertLess(drain_large[0]["http_eof_at_monotonic"],
                        drain_window["terminal_at_monotonic"])
        barrier_reached = next(row for row in summary["event_rows"]
                               if row.get("event") == "continuity_barrier_reached"
                               and row.get("request_id") == drain_large[0]["request_id"])
        barrier_released = next(row for row in summary["event_rows"]
                                if row.get("event") == "continuity_barrier_released"
                                and row.get("request_id") == drain_large[0]["request_id"])
        self.assertLess(barrier_reached["timestamp"], drain_started)
        self.assertLessEqual(drain_started, barrier_released["timestamp"])
        self.assertLess(barrier_released["timestamp"], drain_large[0]["released_at_monotonic"])
        active_large = set()
        for row in summary["event_rows"]:
            if row.get("model") == HIGH_MODEL and row.get("event") == "queued":
                active_large.add(row["request_id"])
            if row.get("model") == HIGH_MODEL and row.get("event") == "released":
                active_large.discard(row["request_id"])
            if drain_started <= row.get("timestamp", 0) <= drain_window["terminal_at_monotonic"]:
                self.assertLessEqual(len(active_large), 1)
        self.assertTrue(summary["checks"]["removal_succeeded"])
        events = summary["event_rows"]

        def index(name, **fields):
            return next(i for i, row in enumerate(events) if row.get("event") == name
                        and all(row.get(key) == value for key, value in fields.items()))

        ready = index("ready", worker="small-1")
        b_commit = index("placement_committed", operation_id="add-small-1")
        queued = index("queued", worker="small-1", experiment_phase="B-attribution-probe")
        request_id = events[queued]["request_id"]
        admitted = index("admitted", worker="small-1", request_id=request_id)
        draining = index("placement_drain_started", operation_id="remove-small-1")
        released = index("released", worker="small-1", request_id=request_id)
        retired = index("placement_drain_completed", operation_id="remove-small-1")
        d_commit = index("placement_committed", operation_id="remove-small-1")
        self.assertEqual([ready, b_commit, queued, admitted, draining, released, retired, d_commit],
                         sorted([ready, b_commit, queued, admitted, draining, released, retired, d_commit]))
        self.assertGreater(events[draining]["pins"], 0)
        self.assertEqual(events[released]["outcome"], "completed")
        self.assertFalse(any(row.get("event") == "admitted" and row.get("worker") == "small-1"
                             for row in events[draining + 1:]))
        self.assertTrue(any(row.get("request_id") == request_id and row.get("worker") == "small-1"
                            and row.get("outcome") == "completed" for row in summary["request_rows"]))
        add_window = next(row for row in summary["operation_windows"]
                          if row.get("operation_id") == "add-small-1")
        self.assertEqual(set(add_window["completed_models"]), {LOW_MODEL, HIGH_MODEL})
        for request_id in add_window["request_ids"]:
            request = next(row for row in summary["request_rows"]
                           if row.get("request_id") == request_id)
            self.assertGreaterEqual(request["admitted_at_monotonic"],
                                    add_window["started_at_monotonic"])
            self.assertLessEqual(request["http_eof_at_monotonic"],
                                 add_window["terminal_at_monotonic"])
        restored = [row for row in summary["request_rows"] if row.get("phase") == "restored-D"]
        self.assertEqual({row["worker"] for row in restored}, {"small-0", "large-0"})
        for row in restored:
            self.assertEqual(row["outcome"], "completed")
            queued_after_d = index("queued", request_id=row["request_id"], worker=row["worker"])
            self.assertLess(d_commit, queued_after_d)
            self.assertLess(queued_after_d, index("released", request_id=row["request_id"]))
        completed = [row for row in summary["request_rows"] if row.get("outcome") == "completed"]
        self.assertTrue(completed)
        self.assertTrue(all(row.get("event_join_count", 0) >= 3 for row in completed))
        worker_events = [json.loads(line) for path in self.event_files.values() if path.exists()
                         for line in path.read_text(encoding="utf-8").splitlines()]
        completions = [row for row in worker_events if row["kind"] == "completion"]
        self.assertTrue(completions)
        self.assertTrue(all(row["authorized"] for row in completions))
        self.assertEqual(len({row["request_id"] for row in completions}), len(completions))
        self.assertEqual({row["worker"] for row in completions}, {"small-0", "small-1", "large-0"})

    async def test_late_identical_large_request_cannot_replace_probe(self):
        original = Evidence.observe_event

        def release_probe(collector, row):
            original(collector, row)
            if collector.phase() == "B-attribution-probe" and row.get("event") == "queued":
                if row.get("worker") == "small-0":
                    self.probe_pending.write_text("1", encoding="ascii")
                elif row.get("worker") == "small-1":
                    self.probe_release.write_text("1", encoding="ascii")

        with patch.object(Evidence, "observe_event", new=release_probe):
            summary = await self.run_experiment("round-trip", "late_pair")
        self.assertEqual(summary["status"], "pending", summary.get("failure"))
        self.assertTrue(summary["checks"]["B_to_D_large_continuity"])
        queued = [row for row in summary["event_rows"]
                  if row.get("event") == "queued" and row.get("model") == HIGH_MODEL]
        late_index = next(i for i, row in enumerate(queued)
                          if row.get("request_id") == self.late_request_id)
        continuity = next(row for row in summary["request_rows"]
                          if row.get("model") == HIGH_MODEL
                          and row.get("phase") == "B-attribution-probe")
        probe_index = next(i for i, row in enumerate(queued)
                           if row.get("request_id") == continuity["request_id"])
        self.assertLess(late_index, probe_index)
        self.assertNotEqual(self.late_request_id, continuity["request_id"])
        self.assertFalse(any(row.get("event") == "continuity_barrier_reached"
                             and row.get("request_id") == self.late_request_id
                             for row in summary["event_rows"]))
        self.assertEqual(continuity["requested_min_tokens"], 64)
        self.assertEqual(continuity["requested_max_tokens"], 64)
        worker_events = [json.loads(line) for path in self.event_files.values() if path.exists()
                         for line in path.read_text(encoding="utf-8").splitlines()]
        payload = next(row for row in worker_events if row.get("kind") == "completion"
                       and row.get("request_id") == continuity["request_id"])
        self.assertEqual((payload["min_tokens"], payload["max_tokens"]), (64, 64))
        competitor = next(row for row in worker_events if row.get("kind") == "completion"
                          and row.get("request_id") == self.late_request_id)
        self.assertEqual((competitor["min_tokens"], competitor["max_tokens"]), (64, 64))

    async def test_short_worker_completion_fails_minimum(self):
        original = Evidence.observe_event

        def release_probe(collector, row):
            original(collector, row)
            if collector.phase() == "B-attribution-probe" and row.get("event") == "queued":
                if row.get("worker") == "small-0":
                    self.probe_pending.write_text("1", encoding="ascii")
                elif row.get("worker") == "small-1":
                    self.probe_release.write_text("1", encoding="ascii")

        for mode in ("short_completion", "forged_count"):
            with self.subTest(mode=mode), patch.object(Evidence, "observe_event", new=release_probe):
                summary = await self.run_experiment("round-trip", mode)
            self.assertEqual(summary["status"], "incomplete")
            self.assertTrue(any(row.get("model") == HIGH_MODEL
                                and row.get("requested_min_tokens") == 64
                                and row.get("http_status") == 502
                                for row in summary["request_rows"]))

    async def test_degraded_removal_cannot_accept_restored_membership(self):
        from src.placement_executor import PlacementExecutor

        original_execute = PlacementExecutor.execute_live
        original_observe = Evidence.observe_event

        async def degrade_removal(executor, target, adapter, **kwargs):
            result = await original_execute(executor, target, adapter, **kwargs)
            if target == "D":
                return dict(result, status="degraded")
            return result

        def release_probe(collector, row):
            original_observe(collector, row)
            if collector.phase() == "B-attribution-probe" and row.get("event") == "queued":
                if row.get("worker") == "small-0":
                    self.probe_pending.write_text("1", encoding="ascii")
                elif row.get("worker") == "small-1":
                    self.probe_release.write_text("1", encoding="ascii")

        with patch.object(PlacementExecutor, "execute_live", new=degrade_removal), \
             patch.object(Evidence, "observe_event", new=release_probe):
            summary = await self.run_experiment("round-trip", "degraded-removal")
        self.assertEqual(summary["observed_placements"][-1], "D")
        self.assertEqual(summary["operations"][-1]["status"], "degraded")
        self.assertIs(summary["checks"]["removal_succeeded"], False)
        self.assertEqual(summary["status"], "incomplete")

    async def test_ready_replica_is_not_routable_until_b_commits(self):
        original_commit = MultiWorkerManager.commit_placement
        original_observe = Evidence.observe_event
        activation_ready = asyncio.Event()
        allow_commit = asyncio.Event()
        observations = []

        async def hold_activation(manager, target, worker_ids, **kwargs):
            if target == "B":
                worker = manager.workers["small-1"]
                self.assertEqual(worker.state, "ready")
                self.assertTrue(worker.engine.is_alive())
                self.assertIn(("small-1", worker.generation), manager.runtime_identity)
                self.assertEqual(manager.active_worker_ids, {"small-0", "large-0"})
                activation_ready.set()
                await asyncio.wait_for(allow_commit.wait(), 20)
            return await original_commit(manager, target, worker_ids, **kwargs)

        def observe(collector, row):
            original_observe(collector, row)
            observations.append(row)
            if collector.phase() == "B-attribution-probe":
                if row.get("event") == "queued" and row.get("worker") == "small-0":
                    self.probe_pending.write_text("1", encoding="ascii")
                if row.get("event") == "queued" and row.get("worker") == "small-1":
                    self.probe_release.write_text("1", encoding="ascii")

        with patch.object(MultiWorkerManager, "commit_placement", new=hold_activation), \
             patch.object(Evidence, "observe_event", new=observe):
            run = asyncio.create_task(self.run_experiment("round-trip", "activation-barrier"))
            try:
                await asyncio.wait_for(activation_ready.wait(), 20)
                async with httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                             timeout=5, headers={
                    "authorization": "Bearer fixture-public-api-token",
                }) as client:
                    response = await client.post(f"http://127.0.0.1:{self.gateway_port}/v1/chat/completions",
                        json={"model": "Qwen/Qwen2.5-0.5B-Instruct",
                              "messages": [{"role": "user", "content": "Say hello"}],
                              "max_tokens": 8, "temperature": 0, "top_p": 1, "stream": False})
                request_id = response.headers["x-request-id"]
                validate_public_completion(response.content, status=response.status_code,
                    content_type=response.headers["content-type"], request_id=request_id,
                    model="Qwen/Qwen2.5-0.5B-Instruct")
                selected = [row for row in observations if row.get("request_id") == request_id
                            and row.get("event") in {"queued", "admitted"}]
                self.assertEqual({row["event"] for row in selected}, {"queued", "admitted"})
                self.assertEqual({row["worker"] for row in selected}, {"small-0"})
                self.assertFalse(any(row.get("event") == "placement_committed"
                                     and row.get("target") == "B" for row in observations))
            except BaseException:
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
                raise
            finally:
                allow_commit.set()
            summary = await asyncio.wait_for(run, 120)
        self.assertEqual(summary["status"], "pending", summary.get("failure"))
        self.assertTrue(summary["checks"]["added_replica_served"])
        self.assert_added_worker_retired(summary)
        self.assertTrue(any(row.get("worker") == "small-1" and row.get("outcome") == "completed"
                            for row in summary["request_rows"]))

    async def test_probe_holds_continuity_until_draining_request_finishes(self):
        original = Evidence.observe_event
        draining = asyncio.Event()
        probe_queues = []

        def hold_drain(collector, row):
            original(collector, row)
            if row.get("event") == "queued" and row.get("model") == (
                    "Qwen/Qwen2.5-0.5B-Instruct") and collector.phase() in (
                    "B-attribution-probe", "B-to-D-drain-overlap"):
                probe_queues.append(row)
                if row.get("worker") == "small-0":
                    self.probe_pending.write_text("1", encoding="ascii")
                elif row.get("worker") == "small-1":
                    self.probe_release.write_text("1", encoding="ascii")
            if (row.get("event") == "placement_drain_started"
                    and row.get("operation_id") == "remove-small-1"):
                draining.set()

        with patch.object(Evidence, "observe_event", new=hold_drain):
            run = asyncio.create_task(self.run_experiment("round-trip", "held-probe"))
            try:
                await asyncio.wait_for(draining.wait(), 20)
                self.assertEqual({row["worker"] for row in probe_queues}, {"small-0", "small-1"})
                self.assertEqual(len({row["request_id"] for row in probe_queues}), 2)
                self.assertEqual(len(probe_queues), 2)
            finally:
                if not draining.is_set():
                    run.cancel()
                    await asyncio.gather(run, return_exceptions=True)
            summary = await asyncio.wait_for(run, 120)
        self.assertEqual(summary["status"], "pending", summary.get("failure"))
        self.assertEqual(len(probe_queues), 2)
        drain = next(i for i, row in enumerate(summary["event_rows"])
                     if row.get("event") == "placement_drain_started"
                     and row.get("operation_id") == "remove-small-1")
        replica_id = next(row["request_id"] for row in probe_queues
                          if row["worker"] == "small-1")
        self.assertTrue(any(row.get("event") == "released" and row.get("request_id") == replica_id
                            for row in summary["event_rows"][drain + 1:]))

    async def test_real_tcp_compensation_is_typed_and_never_serves_added_worker(self):
        summary = await self.run_experiment("compensation")
        self.assertEqual(summary["status"], "pending", json.dumps({
            "failure": summary.get("failure"), "checks": summary.get("checks"),
            "operations": summary.get("operations"),
        }, sort_keys=True))
        self.assertTrue(all(value is True for value in summary["checks"].values()), summary["checks"])
        self.assertEqual(summary["operations"][0]["status"], "rolled_back")
        self.assert_added_worker_retired(summary)
        events = summary["event_rows"]
        ready = next(i for i, row in enumerate(events)
                     if row.get("event") == "ready" and row.get("worker") == "small-1")
        injected = next(i for i, row in enumerate(events)
                        if row.get("event") == "activation_failure_injected"
                        and row.get("operation_id") == "inject-add-small-1")
        self.assertLess(ready, injected)
        self.assertEqual(events[injected]["worker"], "small-1")
        self.assertEqual(events[injected]["generation"], events[ready]["generation"])
        self.assertEqual(events[injected]["phase"], "post_readiness_precommit")
        self.assertFalse(any(row.get("event") == "placement_committed"
                             and row.get("operation_id") == "inject-add-small-1" for row in events))
        self.assertEqual(summary["operations"][0]["operation_id"], "inject-add-small-1")
        self.assertTrue(summary["checks"]["compensation_continuity"])
        window = next(row for row in summary["operation_windows"]
                      if row.get("operation_id") == "inject-add-small-1")
        self.assertEqual(set(window["completed_models"]), {LOW_MODEL, HIGH_MODEL})
        injection = next(row for row in events
                         if row.get("event") == "activation_failure_injected")
        for request_id in window["request_ids"]:
            request = next(row for row in summary["request_rows"]
                           if row.get("request_id") == request_id)
            self.assertLess(request["http_eof_at_monotonic"], injection["timestamp"])
        journal = next((self.root / "state-compensation-valid").rglob("placement-*.json"))
        record = json.loads(journal.read_text(encoding="utf-8"))
        self.assertEqual((record["operation_id"], record["phase"]),
                         ("inject-add-small-1", "rolled_back"))
        restored = [row for row in summary["request_rows"] if row.get("phase") == "restored-D"]
        self.assertEqual({row["worker"] for row in restored}, {"small-0", "large-0"})
        for row in restored:
            self.assertEqual(row["outcome"], "completed")
            admitted = next(i for i, event in enumerate(events)
                            if event.get("event") == "admitted"
                            and event.get("request_id") == row["request_id"]
                            and event.get("worker") == row["worker"])
            self.assertLess(injected, admitted)
            self.assertTrue(any(event.get("event") == "released"
                                and event.get("request_id") == row["request_id"]
                                for event in events[admitted + 1:]))
        worker_events = [json.loads(line) for path in self.event_files.values() if path.exists()
                         for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertFalse(any(row["kind"] == "completion" and row["worker"] == "small-1"
                             for row in worker_events))

    async def test_malformed_gateway_completions_fail_acceptance_and_keep_diagnostics(self):
        for mode in ("wrong_model", "wrong_identity", "invalid_usage", "invalid_finish",
                     "oversized", "truncated"):
            with self.subTest(mode=mode):
                summary = await self.run_experiment("round-trip", mode=mode)
                self.assertEqual(summary["status"], "incomplete")
                self.assertTrue(any(row["outcome"] != "completed" for row in summary["request_rows"]))
                self.assertTrue(all("Say hello" not in json.dumps(row) for row in summary["request_rows"]))

    async def test_duplicate_key_at_public_gateway_boundary_fails_acceptance(self):
        summary = await self.run_experiment("round-trip", mode="duplicate_key")
        self.assertEqual(summary["status"], "incomplete")
        self.assertTrue(any(row.get("error_code") == "invalid_completion"
                            and row.get("http_status") == 200
                            and row.get("request_id") for row in summary["request_rows"]))
        self.assertTrue(any(path.exists() and path.read_text(encoding="utf-8")
                            for path in self.event_files.values()))

    async def test_strict_shared_response_validator_rejects_duplicate_json_keys(self):
        raw = (b'{"id":"chatcmpl-0123456789abcdef0123456789abcdef",'
               b'"object":"chat.completion","created":1,"model":"m","model":"m",'
               b'"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}')
        with self.assertRaisesRegex(ValueError, "duplicate_json_key"):
            validate_public_completion(raw, status=200, content_type="application/json",
                request_id="0123456789abcdef0123456789abcdef", model="m")

    async def test_public_validator_rejects_short_completion(self):
        request_id = "0123456789abcdef0123456789abcdef"
        response = {"id": "chatcmpl-" + request_id, "object": "chat.completion", "created": 1,
                    "model": HIGH_MODEL, "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        with self.assertRaisesRegex(ValueError, "completion_below_minimum"):
            validate_public_completion(json.dumps(response).encode(), status=200,
                content_type="application/json", request_id=request_id, model=HIGH_MODEL,
                max_tokens=64, min_tokens=64)
        response["choices"][0]["token_ids"] = [13]
        response["usage"].update(completion_tokens=64, total_tokens=65)
        with self.assertRaisesRegex(ValueError, "completion_token_identity_mismatch"):
            validate_public_completion(json.dumps(response).encode(), status=200,
                content_type="application/json", request_id=request_id, model=HIGH_MODEL,
                max_tokens=64, min_tokens=64)

    async def test_cancellation_during_stream_or_event_join_keeps_diagnostic_row(self):
        original_stream = httpx.Response.aiter_bytes
        original_wait = Evidence.wait_for

        async def cancel_stream(response, *args, **kwargs):
            if (response.request.url.path == "/v1/chat/completions"
                    and response.request.url.port == self.gateway_port):
                raise asyncio.CancelledError
            async for chunk in original_stream(response, *args, **kwargs):
                yield chunk

        async def cancel_join(collector, predicate, deadline):
            if collector.phase() == "warmups":
                raise asyncio.CancelledError
            return await original_wait(collector, predicate, deadline)

        for boundary in ("stream", "join"):
            with self.subTest(boundary=boundary), \
                 patch.object(httpx.Response, "aiter_bytes",
                              new=cancel_stream if boundary == "stream" else original_stream), \
                 patch.object(Evidence, "wait_for",
                              new=cancel_join if boundary == "join" else original_wait):
                with self.assertRaises(asyncio.CancelledError):
                    await self.run_experiment("round-trip", f"cancel-{boundary}")
            summary = json.loads((self.root / f"run-round-trip-cancel-{boundary}" /
                                  "experiment.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "incomplete")
            cancelled = [row for row in summary["request_rows"] if row["outcome"] == "cancelled"]
            self.assertEqual(len(cancelled), 1)
            self.assertRegex(cancelled[0]["request_id"], r"^[0-9a-f]{32}$")
            self.assertEqual(cancelled[0]["error_code"], "request_cancelled")
            self.assertEqual(cancelled[0]["phase"], "warmup")

    async def test_terminal_event_join_deadline_is_a_request_timeout(self):
        async def expire_join(_collector, _predicate, _deadline):
            return False

        with patch.object(Evidence, "wait_for", new=expire_join):
            summary = await self.run_experiment("round-trip", "terminal-timeout")
        self.assertEqual(summary["status"], "incomplete")
        timed_out = [row for row in summary["request_rows"] if row.get("outcome") == "timeout"]
        self.assertTrue(timed_out)
        self.assertEqual(timed_out[0]["error_code"], "request_timeout")
        self.assertEqual(timed_out[0]["http_status"], 200)
        self.assertRegex(timed_out[0]["request_id"], r"^[0-9a-f]{32}$")

    async def test_http_timeout_keeps_sanitized_diagnostic_row(self):
        original_stream = httpx.Response.aiter_bytes

        async def timeout_stream(response, *args, **kwargs):
            if (response.request.url.path == "/v1/chat/completions"
                    and response.request.url.port == self.gateway_port):
                raise httpx.ReadTimeout("fixture exception body")
            async for chunk in original_stream(response, *args, **kwargs):
                yield chunk

        with patch.object(httpx.Response, "aiter_bytes", new=timeout_stream):
            summary = await self.run_experiment("round-trip", "http-timeout")
        self.assertEqual(summary["status"], "incomplete")
        timed_out = [row for row in summary["request_rows"] if row["outcome"] == "timeout"]
        self.assertTrue(timed_out)
        self.assertEqual(timed_out[0]["error_code"], "request_timeout")
        self.assertRegex(timed_out[0]["request_id"], r"^[0-9a-f]{32}$")
        self.assertNotIn("fixture exception body", json.dumps(summary))

    async def test_cleanup_cancellation_checkpoints_and_propagates(self):
        original_wait_for = asyncio.wait_for
        original_gather = asyncio.gather
        original_shutdown = MultiWorkerManager.shutdown
        shutdowns = []

        async def observe_shutdown(manager):
            try:
                return await original_shutdown(manager)
            finally:
                shutdowns.append(manager.lifecycle.snapshot())

        for boundary in ("gateway", "traffic", "checkpoint"):
            with self.subTest(boundary=boundary):
                async def interrupt_gateway(awaitable, timeout):
                    result = await original_wait_for(awaitable, timeout)
                    if (boundary == "gateway" and isinstance(awaitable, asyncio.Task)
                            and awaitable.get_name() == "live-placement-gateway"):
                        raise asyncio.CancelledError
                    return result

                async def interrupt_join(*tasks, **kwargs):
                    result = await original_gather(*tasks, **kwargs)
                    target = ("live-continuity-traffic" if boundary == "traffic"
                              else "live-evidence-checkpoint")
                    if boundary != "gateway" and any(isinstance(task, asyncio.Task)
                            and task.get_name() == target for task in tasks):
                        raise asyncio.CancelledError
                    return result

                with patch("src.placement_executor.PlacementExecutor.execute_live",
                           side_effect=RuntimeError("fixture operation failure")), \
                     patch("src.live_placement_experiment.asyncio.wait_for", new=interrupt_gateway), \
                     patch("src.live_placement_experiment.asyncio.gather", new=interrupt_join), \
                     patch.object(MultiWorkerManager, "shutdown", new=observe_shutdown):
                    with self.assertRaises(asyncio.CancelledError):
                        await self.run_experiment("round-trip", f"cleanup-{boundary}")
                summary = json.loads((self.root / f"run-round-trip-cleanup-{boundary}" /
                                      "experiment.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["status"], "incomplete")
                self.assertEqual(summary["failure"]["code"], "child_cancelled")
                self.assertEqual(summary["failure"]["phase"], "cleanup")
                self.assertGreaterEqual(len(summary["request_rows"]), 6)
                self.assertTrue(summary["event_rows"])
                self.assertEqual(len(shutdowns), ("gateway", "traffic", "checkpoint").index(boundary) + 1)
                self.assertIsNone(shutdowns[-1]["owner"])
                self.assertEqual(summary["checks"]["cleanup_complete"], boundary != "gateway")
                self.assertTrue(all(process.poll() is not None for process in self.workers))
                for process in self.workers:
                    with self.assertRaises(ProcessLookupError):
                        os.killpg(process.pid, 0)

    async def test_child_cpu_preflight_never_starts_a_gateway(self):
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join((
            str(ROOT / "tests/fixtures/preflight_guard"), str(ROOT),
            os.environ.get("PYTHONPATH", ""))))
        for scenario in ("round-trip", "compensation"):
            command = [sys.executable, "-m", "src.live_placement_experiment",
                       "--config-b", str(ROOT / "configs/serving-b.json"),
                       "--config-d", str(ROOT / "configs/serving-d.json"),
                       "--scenario", scenario, "--preflight"]
            completed = subprocess.run(command, cwd=ROOT, env=environment,
                                       capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            packet = json.loads(completed.stdout)
            self.assertEqual(packet["scenario"], scenario)
            self.assertEqual(packet["acceptance_id"], "live-db-t4-v2")

    async def test_evidence_failure_still_shuts_down_gateway_and_workers(self):
        original_shutdown = MultiWorkerManager.shutdown
        stopped = []

        async def record_shutdown(manager):
            try:
                return await original_shutdown(manager)
            finally:
                stopped.append(True)

        with patch("src.live_placement_experiment._atomic_json",
                   side_effect=OSError("fixture disk full")), \
             patch.object(MultiWorkerManager, "shutdown", new=record_shutdown):
            summary = await self.run_experiment("compensation", "disk-full")
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["failure"]["code"], "evidence_persistence_failed")
        self.assertTrue(stopped)
        self.assertEqual(summary["cleanup"]["status"], "complete")

    async def test_initial_d_requires_observed_retained_runtime_identity(self):
        for fault in ("ordinal", "uuid", "missing"):
            with self.subTest(fault=fault):
                summary = await self.run_experiment("compensation", f"identity-{fault}",
                                                    identity_fault=fault)
                self.assertEqual(summary["status"], "incomplete")
                self.assertIs(summary["checks"]["initial_D"], False)
                self.assertFalse(summary["operations"])

    async def test_unattributed_and_overflowed_requests_fail_experiment(self):
        original = Evidence.observe_event
        for failure in ("unattributed", "event_overflow", "request_overflow"):
            with self.subTest(failure=failure):
                def altered(collector, row):
                    if failure == "unattributed" and row.get("event") == "queued":
                        return
                    original(collector, row)
                with patch.object(Evidence, "observe_event", new=altered), \
                     patch("src.live_placement_experiment.EVENT_LIMIT",
                           1 if failure == "event_overflow" else 16384), \
                     patch("src.live_placement_experiment.REQUEST_LIMIT",
                           1 if failure == "request_overflow" else 4096):
                    summary = await self.run_experiment("compensation", failure)
                self.assertEqual(summary["status"], "incomplete")
                if failure == "unattributed":
                    self.assertTrue(any("worker" not in row for row in summary["request_rows"]))
                else:
                    self.assertTrue(summary["evidence_bounds"][failure])

    async def test_evidence_collector_marks_request_and_event_overflow(self):
        collector = Evidence()
        with patch("src.live_placement_experiment.REQUEST_LIMIT", 1), \
             patch("src.live_placement_experiment.EVENT_LIMIT", 1):
            collector.add_request({"request_id": "one"})
            collector.add_request({"request_id": "two"})
            collector.observe_event({"event": "ready", "worker": "small-0", "generation": 1})
            collector.observe_event({"event": "ready", "worker": "large-0", "generation": 1})
        self.assertTrue(collector.request_overflow)
        self.assertTrue(collector.event_overflow)
        self.assertEqual(len(collector.requests), 1)
        self.assertEqual(len(collector.events), 1)


if __name__ == "__main__":
    unittest.main()
