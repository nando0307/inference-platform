import asyncio
import unittest
from pathlib import Path

from src.serving_config import load_config
from src.worker_lifecycle import LifecycleError
from src.worker_manager import MultiWorkerManager
from src.vllm_engine import LOW_MODEL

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
        with self.assertRaisesRegex(LifecycleError, "quiescent"):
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
        with self.assertRaises(LifecycleError):
            lifecycle.acquire("replacement")
        self.assertTrue(lifecycle.snapshot()["workers"][worker.definition.id]["quarantined"])
        self.assertTrue(lifecycle.release(owner, worker.definition.id, "same", completed=True))
        self.assertFalse(lifecycle.snapshot()["workers"][worker.definition.id]["quarantined"])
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
        with self.assertRaises(LifecycleError):
            lifecycle.acquire("replacement")
        finish.set()
        with self.assertRaisesRegex(LifecycleError, "Stale"):
            await preparation
        self.assertIsNone(pin.prepared)
        self.assertFalse(lifecycle.pins)
        self.assertEqual(lifecycle.acquire("replacement").instance_id, "replacement")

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

    async def test_shutdown_invalidates_readiness_and_old_owner(self):
        manager = await self.manager()
        owner = self.acquire(manager)
        await manager.shutdown()
        self.assertFalse(manager.lifecycle.snapshot()["ready"])
        with self.assertRaisesRegex(LifecycleError, "Stale"):
            manager.lifecycle.pin(owner, "small-0", 0, "late")

    async def test_remote_worker_lifecycle_is_rejected(self):
        manager = MultiWorkerManager(self.config(), engine_factory=Engine, mode="remote")
        with self.assertRaisesRegex(LifecycleError, "co-located"):
            manager.lifecycle.acquire("remote")


if __name__ == "__main__":
    unittest.main()
