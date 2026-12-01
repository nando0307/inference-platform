import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import threading
import json
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

from src.serving_config import load_config
from src.worker_lifecycle import LifecycleError
from src.model_router import RouterError
from src.worker_manager import MultiWorkerManager
from src.vllm_engine import LOW_MODEL, VLLMEngine

ROOT = Path(__file__).resolve().parents[1]


class Engine:
    def __init__(self, definition, *, prepare_gate=None, fail_prepare=False, stop_gate=None, fail_stop=False):
        self.definition = definition
        self.model = None
        self.alive = False
        self.prepare_gate = prepare_gate
        self.fail_prepare = fail_prepare
        self.stop_gate = stop_gate
        self.fail_stop = fail_stop

    def is_alive(self):
        return self.alive

    async def start(self, model):
        self.model = model
        self.alive = True

    async def prepare(self, model, messages, max_tokens):
        if self.prepare_gate:
            await self.prepare_gate.wait()
        if self.fail_prepare:
            raise ValueError("bad prompt")
        return {"prompt_tokens": 1, "prompt_token_ids": [1]}

    async def stop(self):
        if self.stop_gate:
            await self.stop_gate.wait()
        if self.fail_stop:
            raise RuntimeError("stop uncertain")
        self.model = None
        self.alive = False


class WorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.state_dir.cleanup)
        state_env = patch.dict(os.environ, {"XDG_STATE_HOME": self.state_dir.name})
        state_env.start()
        self.addCleanup(state_env.stop)

    def config(self):
        return load_config(ROOT / "configs/serving-d.json")

    async def manager(self, **kwargs):
        manager = MultiWorkerManager(
            self.config(), engine_factory=lambda row: Engine(row, **kwargs))
        self.assertTrue(await manager.start())

        async def cleanup():
            try:
                await manager.shutdown()
            except RuntimeError:
                if not manager.cleanup_error:
                    raise

        self.addAsyncCleanup(cleanup)
        return manager

    def ready_worker(self, manager):
        return next(w for w in manager.workers.values() if w.definition.model == LOW_MODEL)

    def acquire(self, manager, instance="gateway-a"):
        return manager.lifecycle.acquire(instance)

    async def test_conflicting_owners_native_quiescence_and_fencing(self):
        manager = await self.manager()
        worker = self.ready_worker(manager)
        native = manager.submit(type("Request", (), {"model": LOW_MODEL, "messages": [], "max_tokens": 1})(), "native")
        self.assertIn((worker.definition.id, "native"), manager.lifecycle.pins)
        with self.assertRaisesRegex(LifecycleError, "already owned"):
            self.acquire(manager)
        await native.ready
        await manager.release(native, True)
        owner = self.acquire(manager)
        self.assertFalse(manager.accepting)
        with self.assertRaises(LifecycleError):
            self.acquire(manager, "gateway-b")
        with self.assertRaises(Exception):
            manager.submit(type("Request", (), {"model": LOW_MODEL, "messages": [], "max_tokens": 1})(), "blocked")
        manager.lifecycle.disconnect(owner)
        replacement = self.acquire(manager, "gateway-b")
        with self.assertRaisesRegex(LifecycleError, "Stale"):
            manager.lifecycle.pin(owner, worker.definition.id, worker.generation, "stale")
        self.assertIsNot(owner, replacement)

    async def test_duplicate_pin_is_idempotent_and_disconnect_quarantines_until_completion(self):
        manager = await self.manager()
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        owner = self.acquire(manager)
        first = lifecycle.pin(owner, worker.definition.id, worker.generation, "same")
        self.assertIs(first, lifecycle.pin(owner, worker.definition.id, worker.generation, "same"))
        lifecycle.disconnect(owner)
        self.assertFalse(lifecycle.pins)  # No dispatch was authorized.
        self.assertEqual(lifecycle.acquire("replacement").instance_id, "replacement")

    async def test_prepare_failure_releases_unexecuted_pin(self):
        manager = await self.manager(fail_prepare=True)
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        owner = self.acquire(manager)
        lifecycle.pin(owner, worker.definition.id, worker.generation, "bad")
        with self.assertRaisesRegex(ValueError, "bad prompt"):
            await lifecycle.prepare(owner, worker.definition.id, worker.generation, "bad", LOW_MODEL, [], 1)
        self.assertFalse(lifecycle.pins)
        lifecycle.disconnect(owner)
        self.assertEqual(lifecycle.acquire("replacement").instance_id, "replacement")

    async def test_blocked_prepare_after_disconnect_cannot_publish_or_block_supervision(self):
        entered, finish = asyncio.Event(), asyncio.Event()

        class BlockedEngine(Engine):
            async def prepare(self, model, messages, max_tokens):
                entered.set()
                await finish.wait()
                return {"late": True}

        manager = MultiWorkerManager(self.config(), engine_factory=BlockedEngine)
        self.assertTrue(await manager.start())

        async def cleanup():
            try:
                await manager.shutdown()
            except RuntimeError:
                if not manager.cleanup_error:
                    raise

        self.addAsyncCleanup(cleanup)
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        owner = self.acquire(manager)
        pin = lifecycle.pin(owner, worker.definition.id, worker.generation, "blocked")
        preparation = asyncio.create_task(lifecycle.prepare(
            owner, worker.definition.id, worker.generation, "blocked", LOW_MODEL, [], 1))
        await entered.wait()
        lifecycle.disconnect(owner)
        self.assertEqual(lifecycle.acquire("replacement").instance_id, "replacement")
        finish.set()
        with self.assertRaisesRegex(LifecycleError, "Stale"):
            await preparation
        self.assertIsNone(pin.prepared)
        self.assertFalse(lifecycle.pins)

    async def test_dispatch_marked_before_return_and_unknown_work_retained_until_completion(self):
        manager = await self.manager()
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        owner = self.acquire(manager)
        pin = lifecycle.pin(owner, worker.definition.id, worker.generation, "dispatched")
        await lifecycle.prepare(owner, worker.definition.id, worker.generation, "dispatched", LOW_MODEL, [], 1)
        self.assertIs(pin, lifecycle.authorize_dispatch(owner, worker.definition.id, worker.generation, "dispatched"))
        self.assertTrue(pin.possible_dispatch)
        with self.assertRaisesRegex(LifecycleError, "not current"):
            lifecycle.authorize_dispatch(owner, worker.definition.id, worker.generation, "dispatched")
        self.assertFalse(lifecycle.release(owner, worker.definition.id, "dispatched"))
        lifecycle.disconnect(owner)
        self.assertFalse(lifecycle.release(owner, worker.definition.id, "dispatched"))
        self.assertTrue(lifecycle.release(owner, worker.definition.id, "dispatched", completed=True))

    async def test_drain_blocks_pin_and_authorization_then_retires_generation(self):
        entered, finish = asyncio.Event(), asyncio.Event()
        manager = await self.manager(stop_gate=finish)
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        owner = self.acquire(manager)
        pin = lifecycle.pin(owner, worker.definition.id, worker.generation, "held")
        await lifecycle.prepare(owner, worker.definition.id, worker.generation, "held", LOW_MODEL, [], 1)
        lifecycle.authorize_dispatch(owner, worker.definition.id, worker.generation, "held")
        old_generation = worker.generation
        drain = asyncio.create_task(lifecycle.drain(worker.definition.id, lease=owner))
        while worker.definition.id not in lifecycle.draining:
            await asyncio.sleep(0)
        with self.assertRaisesRegex(LifecycleError, "ready"):
            lifecycle.pin(owner, worker.definition.id, old_generation, "racing")
        with self.assertRaises(LifecycleError):
            lifecycle.authorize_dispatch(owner, worker.definition.id, old_generation, "held")
        self.assertFalse(lifecycle.release(owner, worker.definition.id, "held"))
        finish.set()
        self.assertEqual(await drain, old_generation + 1)
        self.assertIn(old_generation, lifecycle.generations[worker.definition.id])
        self.assertNotIn((worker.definition.id, "held"), lifecycle.pins)
        self.assertFalse(lifecycle.snapshot()["workers"][worker.definition.id]["ready"])
        self.assertIsNotNone(pin)

    async def test_drain_survives_caller_cancellation_and_stop_failure_keeps_quarantine(self):
        entered, finish = asyncio.Event(), asyncio.Event()

        class SlowEngine(Engine):
            async def stop(self):
                entered.set()
                await finish.wait()
                self.alive = False
                self.model = None

        manager = MultiWorkerManager(self.config(), engine_factory=SlowEngine)
        self.assertTrue(await manager.start())

        async def cleanup():
            try:
                await manager.shutdown()
            except RuntimeError:
                if not manager.cleanup_error:
                    raise

        self.addAsyncCleanup(cleanup)
        worker = self.ready_worker(manager)
        lifecycle = manager.lifecycle
        owner = self.acquire(manager)
        pin = lifecycle.pin(owner, worker.definition.id, worker.generation, "active")
        task = asyncio.create_task(lifecycle.drain(worker.definition.id, lease=owner))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(lifecycle.snapshot()["workers"][worker.definition.id]["quarantined"])
        finish.set()
        await lifecycle.drain(worker.definition.id, lease=owner)
        self.assertFalse(lifecycle.pins)
        self.assertIsNotNone(pin)

        await manager.shutdown()
        broken = await self.manager(fail_stop=True)
        broken_lifecycle = broken.lifecycle
        broken_worker = self.ready_worker(broken)
        broken_owner = self.acquire(broken)
        broken_lifecycle.pin(broken_owner, broken_worker.definition.id, broken_worker.generation, "unknown")
        with self.assertRaisesRegex(RuntimeError, "stop uncertain"):
            await broken_lifecycle.drain(broken_worker.definition.id, lease=broken_owner)
        self.assertIn((broken_worker.definition.id, "unknown"), broken_lifecycle.pins)
        self.assertTrue(broken_lifecycle.snapshot()["workers"][broken_worker.definition.id]["quarantined"])
        broken_worker.engine.fail_stop = False
        self.assertEqual(await broken_lifecycle.drain(broken_worker.definition.id, lease=broken_owner),
                         broken_worker.generation)
        self.assertFalse(broken_lifecycle.pins)
        for item in broken.workers.values():
            item.engine.fail_stop = False
        await broken.shutdown()  # A failed first stop must not poison verified recovery.

    async def test_disconnected_uncertain_work_recovers_only_after_generation_stop(self):
        manager = await self.manager()
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        owner = self.acquire(manager)
        pin = lifecycle.pin(owner, worker.definition.id, worker.generation, "orphan")
        await lifecycle.prepare(owner, worker.definition.id, worker.generation, "orphan", LOW_MODEL, [], 1)
        lifecycle.authorize_dispatch(owner, worker.definition.id, worker.generation, "orphan")
        lifecycle.disconnect(owner)
        with self.assertRaises(LifecycleError):
            lifecycle.acquire("too-soon")
        next_generation = await lifecycle.drain(worker.definition.id)
        self.assertEqual(next_generation, pin.generation + 1)
        self.assertFalse(lifecycle.pins)
        self.assertIn(pin.generation, lifecycle.generations[worker.definition.id])
        self.assertEqual(lifecycle.acquire("recovered").instance_id, "recovered")

    async def test_process_failure_retires_disconnected_generation(self):
        manager = await self.manager()
        worker = self.ready_worker(manager)
        lifecycle = manager.lifecycle
        owner = self.acquire(manager)
        lifecycle.pin(owner, worker.definition.id, worker.generation, "orphan")
        await lifecycle.prepare(owner, worker.definition.id, worker.generation, "orphan", LOW_MODEL, [], 1)
        lifecycle.authorize_dispatch(owner, worker.definition.id, worker.generation, "orphan")
        lifecycle.disconnect(owner)

        worker.engine.alive = False
        await manager._probe(worker)

        self.assertFalse(lifecycle.pins)
        self.assertEqual(worker.generation, 1)
        self.assertIn(0, lifecycle.generations[worker.definition.id])
        self.assertEqual(lifecycle.acquire("replacement").instance_id, "replacement")

    async def test_release_process_failure_retires_disconnected_generation(self):
        manager = await self.manager()
        worker = self.ready_worker(manager)
        lease = manager.submit(type("Request", (), {
            "model": LOW_MODEL, "messages": [], "max_tokens": 1})(), "orphan")
        await lease.ready
        await manager.release(lease, True)
        owner = self.acquire(manager)
        lifecycle = manager.lifecycle
        lifecycle.pin(owner, worker.definition.id, worker.generation, "orphan")
        await lifecycle.prepare(owner, worker.definition.id, worker.generation, "orphan", LOW_MODEL, [], 1)
        lifecycle.authorize_dispatch(owner, worker.definition.id, worker.generation, "orphan")
        lifecycle.disconnect(owner)
        worker.engine.alive = False
        lease.dispatched = True

        await manager.release(lease, False)

        self.assertFalse(lifecycle.pins)
        self.assertEqual(worker.generation, 1)
        self.assertIn(0, lifecycle.generations[worker.definition.id])

    async def test_shutdown_retries_after_transient_stop_failure(self):
        manager = await self.manager(fail_stop=True)
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            await manager.shutdown()
        self.assertTrue(manager.cleanup_error)
        self.assertTrue(manager.cleanup_pending)

        for worker in manager.workers.values():
            worker.engine.fail_stop = False
        await manager.shutdown()

        self.assertIsNone(manager.shutdown_task.exception())
        self.assertTrue(manager.cleanup_error)  # Failure history survives verified recovery.
        self.assertFalse(manager.cleanup_pending)  # Current cleanup has succeeded.
        self.assertIsNone(manager.lifecycle._lock_file)

    async def test_shutdown_invalidates_readiness_and_old_owner(self):
        manager = await self.manager()
        owner = self.acquire(manager)
        await manager.shutdown()
        self.assertFalse(manager.lifecycle.snapshot()["ready"])
        with self.assertRaisesRegex(LifecycleError, "Stale"):
            manager.lifecycle.pin(owner, "small-0", 0, "late")

    async def test_restart_rejects_live_group_then_recovers_after_independent_stop(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"],
                                   start_new_session=True, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        try:
            old = MultiWorkerManager(self.config(), engine_factory=Engine)
            self.assertTrue(old.lifecycle.begin_manager())
            worker = self.ready_worker(old)
            old.lifecycle.worker_starting(worker)
            worker.engine.process = process
            old.lifecycle.spawned(worker, process)
            old.lifecycle.worker_started(worker)
            old.lifecycle._lock_file.close()  # Simulate manager death without retiring the group.
            old.lifecycle._lock_file = None
            manager = MultiWorkerManager(self.config(), engine_factory=Engine)
            self.assertFalse(await manager.start())
            with self.assertRaises(LifecycleError):
                manager.lifecycle.acquire("new-owner")
            with self.assertRaises(RouterError):
                manager.submit(type("Request", (), {"model": LOW_MODEL})(), "native")
        finally:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        self.assertTrue(await manager.start())
        self.assertEqual(manager.lifecycle.acquire("new-owner").instance_id, "new-owner")
        await manager.shutdown()

    async def test_stop_timeout_does_not_start_overlapping_cleanup(self):
        entered, finish = asyncio.Event(), asyncio.Event()
        calls = 0

        class SlowStop(Engine):
            async def stop(self):
                nonlocal calls
                calls += 1
                entered.set()
                await finish.wait()
                await super().stop()

        manager = MultiWorkerManager(self.config(), engine_factory=SlowStop)
        self.assertTrue(await manager.start())
        worker = self.ready_worker(manager)
        owner = manager.lifecycle.acquire("gateway")
        manager.lifecycle.pin(owner, worker.definition.id, worker.generation, "held")
        with patch("src.worker_manager.STOP_TIMEOUT", 0.01):
            first = asyncio.create_task(manager.lifecycle.drain(worker.definition.id, lease=owner))
            await entered.wait()
            with self.assertRaises(TimeoutError):
                await first
            self.assertEqual(calls, 1)
            self.assertIn((worker.definition.id, "held"), manager.lifecycle.pins)
            with self.assertRaises(TimeoutError):
                await manager.lifecycle.drain(worker.definition.id, lease=owner)
            self.assertEqual(calls, 1)
        finish.set()
        self.assertEqual(await manager.lifecycle.drain(worker.definition.id, lease=owner), 1)
        self.assertEqual(calls, 1)
        await manager.shutdown()

    async def test_manager_start_journals_spawn_before_readiness(self):
        spawned, ready = asyncio.Event(), asyncio.Event()

        class Spawned(Engine):
            def __init__(self, definition):
                super().__init__(definition)
                self.process = None

            async def start(self, model):
                self.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"],
                                                start_new_session=True, stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL)
                self.on_spawn(self.process)
                spawned.set()
                await ready.wait()
                await super().start(model)

            async def stop(self):
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
                await super().stop()

        manager = MultiWorkerManager(self.config(), engine_factory=Spawned)
        starting = asyncio.create_task(manager.start())
        try:
            await asyncio.wait_for(spawned.wait(), 2)
            worker = self.ready_worker(manager)
            self.assertEqual(manager.lifecycle._read_journal()[worker.definition.id]["pgid"],
                             worker.engine.process.pid)
            self.assertNotEqual(worker.state, "ready")
            ready.set()
            self.assertTrue(await starting)
        finally:
            ready.set()
            await starting
            await manager.shutdown()

    async def test_preflight_failure_without_spawn_clears_live_manager_journal(self):
        manager = MultiWorkerManager(self.config())
        with patch.object(VLLMEngine, "start", side_effect=RuntimeError("preflight failed")):
            self.assertFalse(await manager.start())
        await manager.shutdown()
        replacement = MultiWorkerManager(self.config(), engine_factory=Engine)
        self.assertTrue(await replacement.start())
        await replacement.shutdown()

    async def test_unknown_start_and_second_manager_fail_closed(self):
        manager = await self.manager()
        other = MultiWorkerManager(self.config(), engine_factory=Engine)
        self.assertFalse(await other.start())
        with self.assertRaises(LifecycleError):
            other.lifecycle.acquire("conflict")
        await manager.shutdown()
        lifecycle = manager.lifecycle
        worker = self.ready_worker(manager)
        self.assertTrue(lifecycle.begin_manager())
        lifecycle.worker_starting(worker)  # Crash before the spawned PID is journaled.
        self.assertFalse(lifecycle.finish_manager())
        lifecycle._lock_file.close()  # Simulate process death, retaining unknown journal.
        lifecycle._lock_file = None
        fresh = MultiWorkerManager(self.config(), engine_factory=Engine)
        self.assertFalse(await fresh.start())
        with self.assertRaises(LifecycleError):
            fresh.lifecycle.acquire("unsafe")
        fresh.lifecycle._lock_file.close()

    async def test_remote_worker_lifecycle_is_rejected(self):
        manager = MultiWorkerManager(self.config(), engine_factory=Engine, mode="remote")
        with self.assertRaisesRegex(LifecycleError, "co-located"):
            manager.lifecycle.acquire("remote")


    async def test_port_changes_and_partial_gpu_overlap_cannot_bypass_ownership(self):
        manager = await self.manager()
        owner = self.acquire(manager)
        worker = self.ready_worker(manager)
        lifecycle = manager.lifecycle
        lifecycle.pin(owner, worker.definition.id, 0, "held")
        await lifecycle.prepare(owner, worker.definition.id, 0, "held", LOW_MODEL, [], 1)
        lifecycle.authorize_dispatch(owner, worker.definition.id, 0, "held")
        for rows in (self.config().workers, self.config().workers[:1]):
            changed = tuple(replace(row, id=row.id + "-new",
                                    endpoint=row.endpoint.replace("810", "820")) for row in rows)
            other = MultiWorkerManager(replace(self.config(), workers=changed), engine_factory=Engine)
            try:
                self.assertFalse(await other.start())
                with self.assertRaises(LifecycleError):
                    other.lifecycle.acquire("conflict")
            finally:
                if other.lifecycle._lock_file:
                    other.lifecycle._lock_file.close()
        self.assertIn((worker.definition.id, "held"), lifecycle.pins)

    async def test_disjoint_gpus_can_have_independent_owners(self):
        manager = await self.manager()
        self.acquire(manager)
        rows = tuple(replace(row, gpu_uuid=self.config().hosts["local"].gpu_uuids[1],
                             endpoint=row.endpoint.replace("810", "820")) for row in self.config().workers)
        other = MultiWorkerManager(replace(self.config(), workers=rows), engine_factory=Engine)
        try:
            self.assertTrue(await other.start())
            self.assertEqual(other.lifecycle.acquire("independent").instance_id, "independent")
        finally:
            await other.shutdown()

    async def test_alive_unhealthy_worker_retires_dispatched_pin_and_retries_cleanup(self):
        manager = await self.manager(fail_stop=True)
        worker = self.ready_worker(manager)
        lifecycle = manager.lifecycle
        owner = self.acquire(manager)
        lifecycle.pin(owner, worker.definition.id, 0, "orphan")
        await lifecycle.prepare(owner, worker.definition.id, 0, "orphan", LOW_MODEL, [], 1)
        lifecycle.authorize_dispatch(owner, worker.definition.id, 0, "orphan")
        lifecycle.disconnect(owner)
        with patch("src.worker_manager.httpx.AsyncClient", side_effect=RuntimeError("unreachable")):
            await manager._probe(worker)
        self.assertIsNotNone(worker.stop_task)
        self.assertIn((worker.definition.id, "orphan"), lifecycle.pins)
        with self.assertRaises(LifecycleError):
            lifecycle.acquire("too-soon")
        self.assertTrue(worker.engine.is_alive())
        worker.engine.fail_stop = False
        await manager._probe(worker)
        self.assertFalse(worker.engine.is_alive())
        self.assertFalse(lifecycle.pins)
        self.assertEqual(worker.generation, 1)
        self.assertEqual(lifecycle.acquire("recovered").instance_id, "recovered")
        for item in manager.workers.values():
            item.engine.fail_stop = False

    async def test_restart_with_changed_ports_and_worker_ids_checks_old_group(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"],
                                   start_new_session=True, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        old = MultiWorkerManager(self.config(), engine_factory=Engine)
        other = None
        try:
            self.assertTrue(old.lifecycle.begin_manager())
            worker = self.ready_worker(old)
            old.lifecycle.worker_starting(worker)
            old.lifecycle.spawned(worker, process)
            old.lifecycle._lock_file.close()
            old.lifecycle._lock_file = None
            rows = tuple(replace(row, id=row.id + "-new", endpoint=row.endpoint.replace("810", "820"))
                         for row in self.config().workers)
            other = MultiWorkerManager(replace(self.config(), workers=rows), engine_factory=Engine)
            self.assertFalse(await other.start())
            with self.assertRaises(LifecycleError):
                other.lifecycle.acquire("unsafe")
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            self.assertTrue(await other.start())
            other.lifecycle.acquire("recovered")
            await other.shutdown()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            if old.lifecycle._lock_file:
                old.lifecycle._lock_file.close()
            if other and other.lifecycle._lock_file:
                other.lifecycle._lock_file.close()


    async def test_thread_backed_stop_survives_timeout_and_waiter_cancellation(self):
        entered, finish = threading.Event(), threading.Event()
        calls = 0

        class ThreadStop(Engine):
            async def stop(self):
                def physical_stop():
                    nonlocal calls
                    calls += 1
                    entered.set()
                    if not finish.wait(5):
                        raise RuntimeError("test cleanup gate expired")
                await asyncio.to_thread(physical_stop)
                await super().stop()

        manager = MultiWorkerManager(self.config(), engine_factory=ThreadStop)
        await manager.start()
        worker = self.ready_worker(manager)
        try:
            with patch("src.worker_manager.STOP_TIMEOUT", 0.01):
                with self.assertRaises(TimeoutError):
                    await manager.lifecycle.drain(worker.definition.id)
                self.assertTrue(entered.is_set())
                self.assertFalse(worker.stop_task.done())
                with self.assertRaises(TimeoutError):
                    await manager.lifecycle.drain(worker.definition.id)
                self.assertEqual(calls, 1)
            waiter = asyncio.create_task(manager.lifecycle.drain(worker.definition.id))
            await asyncio.sleep(0)
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter
            self.assertFalse(worker.stop_task.done())
            finish.set()
            await manager.lifecycle.drain(worker.definition.id)
            self.assertEqual(calls, 1)
        finally:
            finish.set()
            await manager.shutdown()

    async def test_legacy_journal_unknown_or_permission_denied_blocks_changed_config(self):
        manager = MultiWorkerManager(self.config(), engine_factory=Engine)
        directory = manager.lifecycle._state_dir
        directory.mkdir(parents=True)
        journal = directory / ("a" * 64 + ".json")
        state = {"version": 1, "pool": "a" * 64,
                 "workers": {"legacy": {"generation": 0, "pgid": None}}}
        journal.write_text(json.dumps(state))
        self.assertFalse(await manager.start())
        self.assertIsNone(manager.lifecycle._lock_file)
        state["workers"]["legacy"]["pgid"] = 12345
        journal.write_text(json.dumps(state))
        with patch("src.worker_lifecycle.os.killpg", side_effect=PermissionError("unknown group")):
            self.assertFalse(await manager.start())
        self.assertTrue(journal.exists())
        with patch("src.worker_lifecycle.os.killpg", side_effect=ProcessLookupError):
            self.assertTrue(await manager.start())
        self.assertFalse(journal.exists())
        await manager.shutdown()

    async def test_live_legacy_manager_lock_blocks_new_manager(self):
        import fcntl
        manager = MultiWorkerManager(self.config(), engine_factory=Engine)
        directory = manager.lifecycle._state_dir
        directory.mkdir(parents=True)
        with (directory / ("b" * 64 + ".lock")).open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(await manager.start())
            self.assertIsNone(manager.lifecycle._lock_file)
        self.assertTrue(await manager.start())
        await manager.shutdown()


if __name__ == "__main__":
    unittest.main()
