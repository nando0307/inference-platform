import asyncio
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from src.live_placement_adapter import LivePlacementAdapter, PlacementRejected, catalog_config
from src.live_placement_experiment import preflight
from src.placement_executor import PlacementExecutor
from src.serving_config import load_config
from src.vllm_engine import LOW_MODEL, VLLMEngine
from src.model_router import RoutingRequest
from src.worker_manager import MultiWorkerManager

ROOT = Path(__file__).resolve().parents[1]


class Engine:
    def __init__(self, worker):
        self.worker = worker
        self.model = None
        self.alive = False
        self.on_spawn = None

    def is_alive(self):
        return self.alive

    async def start(self, model):
        self.model, self.alive = model, True

    async def stop(self):
        self.model, self.alive = None, False

    async def prepare(self, model, messages, max_tokens):
        return {"prompt_tokens": 1, "prompt_token_ids": [1], "eos_token_ids": [2],
                "formatted_prompt_sha256": "p", "chat_template_sha256": "t"}


class LivePlacementAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        platform = patch("src.live_placement_adapter.sys.platform", "linux")
        platform.start()
        self.addCleanup(platform.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"XDG_STATE_HOME": self.tmp.name})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.tmp.cleanup)
        self.configs = {key: load_config(ROOT / f"configs/serving-{key.lower()}.json") for key in ("B", "D")}
        self.catalog, initial = catalog_config(self.configs, "D")
        self.manager = MultiWorkerManager(self.catalog, engine_factory=Engine, initial_workers=initial)
        self.assertTrue(await self.manager.start())
        self.addAsyncCleanup(self.manager.shutdown)
        self.adapter = LivePlacementAdapter(self.manager, self.configs,
            resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available",
                                           "memory_total_bytes": 1000, "memory_used_bytes": 100},
            runtime_evidence_verifier=lambda worker, generation: {
                "gpu_uuid": worker.gpu_uuid, "cuda_ordinal": 0,
                "visible_device_count": 1, "pid": 100 + generation,
                "pgid": 100 + generation, "start_ticks": 10,
                "source": "test_controlled_engine"})

    async def test_d_to_b_to_d_preserves_gateway_admission_and_replica_membership(self):
        self.assertEqual(self.manager.active_worker_ids, {"small-0", "large-0"})
        result = await self.adapter.transition("B", operation_id="to-b", deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(self.manager.active_placement, "B")
        self.assertEqual(self.manager.snapshot()["placement"], "B")
        self.assertEqual(self.manager.snapshot()["models"][LOW_MODEL]["ready"], 2)
        self.assertEqual(result["runtime_identity"]["gpu_uuid"],
                         self.manager.workers["small-1"].definition.gpu_uuid)
        lease = self.manager.submit(RoutingRequest(model=LOW_MODEL,
            messages=[{"role": "user", "content": "hello"}], max_tokens=1), "live-b")
        self.assertIn(lease.worker.definition.id, {"small-0", "small-1"})
        self.manager.cancel_waiting(lease)
        await asyncio.sleep(0)
        result = await self.adapter.transition("D", operation_id="to-d", deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(self.manager.active_worker_ids, {"small-0", "large-0"})
        self.assertEqual(self.manager.workers["small-1"].state, "stopped")

    async def test_remote_manager_rejects_live_partial_start(self):
        with self.assertRaisesRegex(ValueError, "complete worker set"):
            MultiWorkerManager(self.catalog, engine_factory=Engine, mode="remote",
                initial_workers={worker.id for worker in self.configs["D"].workers})

    async def test_cached_success_requires_fresh_serving_health(self):
        await self.adapter.transition("B", operation_id="healthy-then-down",
            deadline=asyncio.get_running_loop().time() + 5)
        worker = self.manager.workers["small-1"]

        class UnresponsiveVLLM(VLLMEngine):
            def __init__(self):
                self.base_url = worker.definition.endpoint

            def is_alive(self):
                return True

        real_client = httpx.AsyncClient

        def unreachable(*args, **kwargs):
            return real_client(transport=httpx.MockTransport(
                lambda request: httpx.Response(503 if request.url.path == "/health" else 200,
                    json={"data": [{"id": worker.definition.model}]})), **kwargs)

        with patch.object(worker, "engine", UnresponsiveVLLM()), patch.object(
                self.manager, "_verify_replica_identity"), patch(
                "src.live_placement_adapter.httpx.AsyncClient", side_effect=unreachable):
            with self.assertRaisesRegex(PlacementRejected, "unresolved"):
                await self.adapter.transition("B", operation_id="healthy-then-down",
                    deadline=asyncio.get_running_loop().time() + 5)
            with self.assertRaisesRegex(PlacementRejected, "health"):
                await self.adapter.transition("D", operation_id="unhealthy-source",
                    deadline=asyncio.get_running_loop().time() + 5)
        self.assertTrue(worker.engine.is_alive())

    async def test_hardware_scope_rejects_non_t4_and_non_linux(self):
        with self.assertRaisesRegex(ValueError, "two verified T4"):
            LivePlacementAdapter(self.manager, self.configs,
                resource_probe=lambda _uuid: {"name": "NVIDIA A100"})
        with patch("src.live_placement_adapter.sys.platform", "darwin"):
            with self.assertRaisesRegex(ValueError, "local Linux"):
                LivePlacementAdapter(self.manager, self.configs,
                    resource_probe=lambda _uuid: {"name": "Tesla T4"})
        with patch.object(self.manager, "selector", lambda *_args: ("small-0", {})):
            with self.assertRaisesRegex(ValueError, "Python routing"):
                LivePlacementAdapter(self.manager, self.configs,
                    resource_probe=lambda _uuid: {"name": "Tesla T4"})
            with self.assertRaisesRegex(PlacementRejected, "Python routing"):
                await self.adapter.transition("B", operation_id="wrong-selector",
                    deadline=asyncio.get_running_loop().time() + 5)

    async def test_experiment_packet_records_effective_policy(self):
        _, _, packet = preflight(self.configs, "round-trip", 1568)
        self.assertEqual(packet["routing_policy"], "least-inflight")
        self.assertEqual(packet["routing_policy_source"], "D")
        changed = dict(self.configs)
        changed["D"] = replace(changed["D"], policy="round-robin")
        _, _, revised = preflight(changed, "round-trip", 1568)
        self.assertEqual(revised["routing_policy"], "round-robin")
        _, _, compensation = preflight(self.configs, "compensation", 1568)
        self.assertEqual(compensation["attempted_sequence"], ["D", "B", "D"])
        self.assertNotIn("sequence", compensation)
        self.assertNotIn("observed_placements", compensation)

    @unittest.skipUnless(sys.platform == "linux", "Linux directory fsync required")
    async def test_placement_journal_syncs_new_directory_and_archive(self):
        synced = []
        real_fsync = os.fsync

        def record(fd):
            stat = os.fstat(fd)
            synced.append((stat.st_dev, stat.st_ino))
            real_fsync(fd)

        journal_dir = self.adapter._journal.parent
        self.assertFalse(journal_dir.exists())
        with patch("src.live_placement_adapter.os.fsync", side_effect=record):
            await self.adapter.transition("B", operation_id="durable", deadline=asyncio.get_running_loop().time() + 5)
            directory = journal_dir.stat()
            parent = journal_dir.parent.stat()
            self.assertIn((directory.st_dev, directory.st_ino), synced)
            self.assertIn((parent.st_dev, parent.st_ino), synced)
            with self.assertRaisesRegex(PlacementRejected, "recovery is not proven"):
                await self.adapter.acknowledge_reconstructed_layout()
            await self.manager.shutdown()
            initial = {worker.id for worker in self.configs["D"].workers}
            restarted = MultiWorkerManager(self.catalog, engine_factory=Engine, initial_workers=initial)
            self.assertTrue(await restarted.start())
            self.addAsyncCleanup(restarted.shutdown)
            adapter = LivePlacementAdapter(restarted, self.configs,
                resource_probe=lambda _uuid: {"name": "Tesla T4"})
            self.assertTrue(adapter._interrupted)
            synced.clear()
            await adapter.acknowledge_reconstructed_layout()
            self.assertIn((directory.st_dev, directory.st_ino), synced)
            self.assertFalse(adapter._interrupted)
        self.assertFalse(self.adapter._journal.exists())

    async def test_checkpoint_failure_during_compensation_still_stops_new_replica(self):
        persist = self.adapter._persist

        def fail_checkpoint(record):
            if record["phase"] == "compensating":
                raise OSError("journal full")
            persist(record)

        with patch.object(self.adapter, "_persist", side_effect=fail_checkpoint), patch.object(
                self.manager, "commit_placement", side_effect=RuntimeError("activation failed")):
            outcome = await PlacementExecutor(self.configs).execute_live("B", self.adapter,
                operation_id="failed-checkpoint", deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(outcome["status"], "degraded")
        self.assertEqual(self.manager.active_placement, "D")
        self.assertFalse(self.manager.workers["small-1"].engine.is_alive())
        self.assertTrue(self.adapter._interrupted)

    async def test_success_checkpoint_failure_keeps_committed_replica(self):
        persist = self.adapter._persist

        def fail_checkpoint(record):
            if record["phase"] == "succeeded":
                raise OSError("journal full")
            persist(record)

        with patch.object(self.adapter, "_persist", side_effect=fail_checkpoint):
            outcome = await PlacementExecutor(self.configs).execute_live("B", self.adapter,
                operation_id="committed-checkpoint", deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(outcome["status"], "degraded")
        self.assertEqual(outcome["last_verified"], "B")
        self.assertEqual(self.manager.active_placement, "B")
        self.assertTrue(self.manager.workers["small-1"].engine.is_alive())
        self.assertTrue(self.adapter._interrupted)

    async def test_failed_drain_records_ready_restoration(self):
        await self.adapter.transition("B", operation_id="before-failed-drain",
            deadline=asyncio.get_running_loop().time() + 5)
        worker = self.manager.workers["small-1"]

        async def fail_drain(*args, **kwargs):
            worker.state = "draining"
            self.manager.emit("placement_drain_started", worker, operation_id="failed-drain")
            raise RuntimeError("drain interrupted")

        with patch.object(self.manager, "drain_replica", side_effect=fail_drain):
            with self.assertRaises(RuntimeError):
                await self.adapter.transition("D", operation_id="failed-drain",
                    deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(worker.state, "ready")
        self.assertEqual(self.manager.active_placement, "B")
        self.assertEqual([event["event"] for event in self.manager.events
                          if event.get("operation_id") == "failed-drain"
                          or event.get("placement_operation") == "restore_replica"],
                         ["placement_drain_started", "ready"])

    async def test_cancelled_drain_retires_and_restarts_before_reporting_rollback(self):
        await self.adapter.transition("B", operation_id="start-before-cancel",
            deadline=asyncio.get_running_loop().time() + 5)
        worker = self.manager.workers["small-1"]
        generation = worker.generation
        stopping, resume = asyncio.Event(), asyncio.Event()

        async def slow_stop():
            stopping.set()
            await resume.wait()
            await Engine.stop(worker.engine)

        worker.engine.stop = slow_stop
        task = asyncio.create_task(self.adapter.transition("D", operation_id="cancel-drain",
            deadline=asyncio.get_running_loop().time() + 5))
        await asyncio.wait_for(stopping.wait(), 1)
        task.cancel()
        resume.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.manager.active_placement, "B")
        self.assertEqual(worker.state, "ready")
        self.assertTrue(worker.engine.is_alive())
        self.assertEqual(worker.generation, generation + 1)

    async def test_cancel_after_retirement_restarts_advanced_generation(self):
        await self.adapter.transition("B", operation_id="start-before-retirement",
            deadline=asyncio.get_running_loop().time() + 5)
        worker = self.manager.workers["small-1"]
        generation = worker.generation

        async def cancel_before_commit(*args, **kwargs):
            self.assertEqual(worker.generation, generation + 1)
            self.assertEqual(worker.state, "stopped")
            asyncio.current_task().cancel()
            await asyncio.sleep(0)

        with patch.object(self.manager, "commit_placement", side_effect=cancel_before_commit):
            with self.assertRaises(asyncio.CancelledError):
                await self.adapter.transition("D", operation_id="cancel-after-retirement",
                    deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(worker.generation, generation + 1)
        self.assertEqual(worker.state, "ready")
        self.assertTrue(worker.engine.is_alive())
        self.assertEqual(self.manager.active_placement, "B")

    async def test_repeated_round_trip_retires_each_generation(self):
        worker = self.manager.workers["small-1"]
        for round_number in range(2):
            generation = worker.generation
            await self.adapter.transition("B", operation_id=f"add-{round_number}",
                deadline=asyncio.get_running_loop().time() + 5)
            self.assertTrue(worker.engine.is_alive())
            await self.adapter.transition("D", operation_id=f"remove-{round_number}",
                deadline=asyncio.get_running_loop().time() + 5)
            self.assertFalse(worker.engine.is_alive())
            self.assertEqual(worker.generation, generation + 1)
            self.assertNotIn(worker.definition.id, self.manager.active_worker_ids)

    async def test_verified_replica_stays_out_of_routing_until_manager_commit(self):
        worker = self.manager.workers["small-1"]
        await self.manager.start_replica(worker.definition.id,
            expected_generation=worker.generation,
            deadline=asyncio.get_running_loop().time() + 5,
            runtime_evidence_verifier=lambda definition, _generation: {
                "gpu_uuid": definition.gpu_uuid, "cuda_ordinal": 0,
                "visible_device_count": 1, "pid": 400, "pgid": 400,
                "start_ticks": 20, "source": "test_controlled_engine"})
        self.assertEqual(worker.state, "ready")
        self.assertEqual(self.manager.active_worker_ids, {"small-0", "large-0"})
        lease = self.manager.submit(RoutingRequest(model=LOW_MODEL,
            messages=[{"role": "user", "content": "hello"}], max_tokens=1), "before-commit")
        self.assertEqual(lease.worker.definition.id, "small-0")
        self.manager.cancel_waiting(lease)
        await asyncio.sleep(0)

    async def test_add_replica_while_retained_request_is_pinned(self):
        lease = self.manager.submit(RoutingRequest(model=LOW_MODEL,
            messages=[{"role": "user", "content": "hello"}], max_tokens=1), "retained")
        await lease.ready
        try:
            result = await self.adapter.transition("B", operation_id="busy-add",
                deadline=asyncio.get_running_loop().time() + 5)
            self.assertEqual(result["status"], "succeeded")
            self.manager.authorize_dispatch(lease)
            lease.dispatched = True
        finally:
            await self.manager.release(lease, True)

    async def test_preaccepted_request_dispatches_during_graceful_drain(self):
        await self.adapter.transition("B", operation_id="setup-b",
            deadline=asyncio.get_running_loop().time() + 5)
        busy = self.manager.submit(RoutingRequest(model=LOW_MODEL,
            messages=[{"role": "user", "content": "hello"}], max_tokens=1), "busy-original")
        await busy.ready
        lease = self.manager.submit(RoutingRequest(model=LOW_MODEL,
            messages=[{"role": "user", "content": "hello"}], max_tokens=1), "drain-request")
        await lease.ready
        self.assertEqual(lease.worker.definition.id, "small-1")
        task = asyncio.create_task(self.adapter.transition("D", operation_id="busy-drain",
            deadline=asyncio.get_running_loop().time() + 5))
        await asyncio.sleep(0.01)
        try:
            self.assertEqual(lease.worker.state, "draining")
            self.manager.authorize_dispatch(lease)
            lease.dispatched = True
        finally:
            await self.manager.release(lease, True)
            await self.manager.release(busy, True)
            await task

    async def test_a_to_c_retained_spec_change_is_rejected_before_mutation(self):
        configs = {key: load_config(ROOT / f"configs/serving-{key.lower()}.json") for key in ("A", "C")}
        with self.assertRaisesRegex(ValueError, "conflicting execution specs"):
            catalog_config(configs, "A")

    async def test_unknown_resource_telemetry_rejects_replica_start(self):
        adapter = LivePlacementAdapter(self.manager, self.configs,
            resource_probe=lambda _uuid: {"name": "Tesla T4"})
        with self.assertRaisesRegex(PlacementRejected, "memory evidence"):
            await adapter.transition("B", operation_id="to-b", deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(self.manager.active_placement, "D")
        self.assertEqual(self.manager.workers["small-1"].state, "stopped")

    async def test_wrong_runtime_gpu_is_compensated_before_routing(self):
        adapter = LivePlacementAdapter(self.manager, self.configs,
            resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available",
                                           "memory_total_bytes": 1000, "memory_used_bytes": 100},
            runtime_evidence_verifier=lambda _worker, _generation: {
                "gpu_uuid": "GPU-wrong", "cuda_ordinal": 0, "visible_device_count": 1})
        with self.assertRaisesRegex(RuntimeError, "runtime GPU identity"):
            await adapter.transition("B", operation_id="wrong-gpu",
                                     deadline=asyncio.get_running_loop().time() + 5)
        self.assertEqual(self.manager.active_placement, "D")
        self.assertEqual(self.manager.workers["small-1"].state, "stopped")

    async def test_expired_start_uses_bounded_compensation_and_stays_in_d(self):
        async def never_ready(_model):
            await asyncio.Event().wait()

        self.manager.workers["small-1"].engine.start = never_ready
        with self.assertRaises(TimeoutError):
            await self.adapter.transition("B", operation_id="expired-start",
                deadline=asyncio.get_running_loop().time() + 0.01)
        self.assertEqual(self.manager.active_placement, "D")
        self.assertEqual(self.manager.active_worker_ids, {"small-0", "large-0"})
        self.assertEqual(self.manager.workers["small-1"].state, "stopped")

    async def test_canceled_start_is_compensated_before_transition_returns(self):
        started = asyncio.Event()

        async def wait_for_cancel(_model):
            started.set()
            await asyncio.Event().wait()

        self.manager.workers["small-1"].engine.start = wait_for_cancel
        task = asyncio.create_task(self.adapter.transition("B", operation_id="cancel-start",
            deadline=asyncio.get_running_loop().time() + 30))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.manager.active_placement, "D")
        self.assertEqual(self.manager.workers["small-1"].state, "stopped")
        self.assertFalse(self.manager.placement_tasks)

    async def test_same_operation_revalidates_current_generation_before_cached_success(self):
        result = await self.adapter.transition("B", operation_id="repeatable",
            deadline=asyncio.get_running_loop().time() + 5)
        self.adapter._operations.pop("repeatable")
        repeated = await self.adapter.transition("B", operation_id="repeatable",
            deadline=asyncio.get_running_loop().time() + 5)
        self.assertIn("reverified_at", repeated)
        self.assertEqual(repeated["runtime_identity"], result["runtime_identity"])
        self.manager.workers["small-1"].generation += 1
        with self.assertRaisesRegex(PlacementRejected, "unresolved"):
            await self.adapter.transition("B", operation_id="repeatable",
                deadline=asyncio.get_running_loop().time() + 5)


if __name__ == "__main__":
    unittest.main()


class LiveHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_request_finishes_after_its_replica_is_unrouted(self):
        import httpx
        from src.model_router import create_app
        from tests.test_multi_worker_gateway import FakeWorkerEngine

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "XDG_STATE_HOME": directory, "INFERENCE_API_TOKEN": "test-client"}):
            configs = {key: load_config(ROOT / f"configs/serving-{key.lower()}.json")
                       for key in ("B", "D")}
            for worker in configs["B"].workers:
                os.environ[worker.service_token_env] = "test-worker"
            app = create_app(config=configs["B"], worker_engine_factory=FakeWorkerEngine,
                             placement_configs=configs)
            platform = patch("src.live_placement_adapter.sys.platform", "linux")
            nvml = patch.object(MultiWorkerManager, "_nvml_sample", return_value={"name": "Tesla T4"})
            platform.start()
            nvml.start()
            self.addCleanup(platform.stop)
            self.addCleanup(nvml.stop)
            async with app.router.lifespan_context(app):
                manager = app.state.manager
                busy = manager.submit(RoutingRequest(model=LOW_MODEL,
                    messages=[{"role": "user", "content": "hello"}], max_tokens=1), "busy-http")
                await busy.ready
                entered, finish = asyncio.Event(), asyncio.Event()

                async def upstream(request):
                    entered.set()
                    await finish.wait()
                    return httpx.Response(200, json={"id": "chatcmpl-" + request.headers["x-request-id"], "object": "chat.completion",
                        "model": LOW_MODEL, "created": 1, "prompt_token_ids": [10, 11, 12],
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                                     "finish_reason": "length", "token_ids": [13]}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}})

                await app.state.client.aclose()
                async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as upstream_client:
                    app.state.client = upstream_client
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                            base_url="http://gateway", headers={"authorization": "Bearer test-client"}) as client:
                        request = asyncio.create_task(client.post("/v1/chat/completions", json={
                            "model": LOW_MODEL, "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 1}))
                        await asyncio.wait_for(entered.wait(), 1)
                        removal = asyncio.create_task(app.state.placement_adapter.transition(
                            "D", operation_id="http-cancel", deadline=asyncio.get_running_loop().time() + 5))
                        await asyncio.sleep(0.01)
                        self.assertEqual(manager.workers["small-1"].state, "draining")
                        removal.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await removal
                        self.assertEqual(manager.workers["small-1"].state, "ready")
                        self.assertTrue(manager.workers["small-1"].engine.is_alive())
                        finish.set()
                        self.assertEqual((await request).status_code, 200)
                        entered.clear()
                        finish.clear()
                        request = asyncio.create_task(client.post("/v1/chat/completions", json={
                            "model": LOW_MODEL, "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 1}))
                        await asyncio.wait_for(entered.wait(), 1)
                        removal = asyncio.create_task(app.state.placement_adapter.transition(
                            "D", operation_id="http-drain", deadline=asyncio.get_running_loop().time() + 5))
                        await asyncio.sleep(0.01)
                        self.assertEqual(manager.workers["small-1"].state, "draining")
                        self.assertFalse(removal.done())
                        finish.set()
                        self.assertEqual((await request).status_code, 200)
                        self.assertEqual((await removal)["status"], "succeeded")
                        self.assertEqual(manager.workers["small-1"].requests["completed"], 2)
                        await manager.release(busy, True)
