import asyncio
from dataclasses import asdict, replace
import unittest

from src.placement_executor import PlacementExecutor, SimulatedRuntime
from src.placement_planner import History, Recommendation, SHORT_EXPERIMENT, Step
from src.serving_config import load_config


class FaultRuntime(SimulatedRuntime):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.before = None
        self.after = None
        self.provide_readiness = True
        self.read = None
        self.actions = []

    async def snapshot(self):
        if self.read:
            await self.read()
        return await super().snapshot()

    async def command(self, action, worker, expected, **policy):
        if self.before:
            await self.before(action, worker)
        await super().command(action, worker, expected, **policy)
        if action == "start" and self.provide_readiness:
            await self.update_worker(worker, state="running", ready=True)
        self.actions.append((action, worker))
        if self.after:
            await self.after(action, worker)


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.configs = {name.upper(): load_config(f"configs/serving-{name}.json") for name in "ab"}
        self.old = ("large-1", "small-0")
        first = ("large-0", "large-1", "small-0")
        second = ("large-0", "large-1", "small-0", "small-1")
        target = ("large-0", "small-0", "small-1")
        self.rec = Recommendation(1, 0, "A", "B", "recommend", "test", {}, {}, None,
                                  {"demand": "simulated", "capacity": "simulated", "memory": "simulated"},
                                  asdict(SHORT_EXPERIMENT),
                                  (Step("add", "large-0", 10, self.old, first),
                                   Step("add", "small-1", 10, first, second),
                                   Step("remove", "large-1", 10, second, target)), 0, History())
        self.executor = PlacementExecutor(self.configs)
        self.runtime = FaultRuntime(self.configs, "A", dict.fromkeys(
            {w.id for cfg in self.configs.values() for w in cfg.workers}, .1))

    async def test_success_is_confirmed_and_idempotent(self):
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.placement, result.workers),
                         ("succeeded", "B", frozenset({"large-0", "small-0", "small-1"})))
        self.assertEqual((await self.runtime.snapshot()).workers, result.workers)
        actions = list(self.runtime.actions)
        await self.runtime.update_memory("large-0", .2)
        cached = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((cached.status, cached.placement, cached.workers),
                         (result.status, result.placement, result.workers))
        self.assertEqual(cached.last_verified.memory["large-0"], .2)
        self.assertEqual(self.runtime.actions, actions)
        self.assertIn(("unroute", "large-1"), self.runtime.actions)
        self.assertLessEqual(len(self.executor.events), 512)
        self.assertTrue(all("worker" in event for event in self.executor.events))

    async def test_reject_malformed_path_and_unknown_evidence(self):
        reordered = (Step("add", "small-1", 10, self.old, ("large-1", "small-0", "small-1")),)
        for rec in (replace(self.rec, candidate="A", transition=()),
                    replace(self.rec, transition=reordered),
                    replace(self.rec, transition=(replace(self.rec.transition[0], impact_s=float("nan")),
                                                  *self.rec.transition[1:])),
                    replace(self.rec, history=object()), replace(self.rec, profile={"bad": object()})):
            self.assertEqual((await self.executor.execute(rec, self.runtime)).status, "rejected")
        async def invalid():
            self.runtime.memory_at["large-1"] -= 31
        self.runtime.read = invalid
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "rejected")
        self.assertEqual(self.executor.journal, {})

    async def test_sync_callback_is_not_an_adapter(self):
        result = await self.executor.execute(self.rec, lambda: None)
        self.assertEqual(result.status, "rejected")
        self.assertEqual(self.runtime.members, set(self.old))
        self.assertEqual(self.executor.events[-1]["event"], "placement_rejected")

    async def test_runtime_fences_generation_and_resource_changes(self):
        async def stale(action, worker):
            if action == "start":
                await self.runtime.update_worker(worker, generation=1)
        self.runtime.before = stale
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "failed")
        self.assertNotIn(("start", "large-0"), self.runtime.actions)
        self.assertEqual(self.runtime.members, set(self.old))
        self.assertEqual(result.workers, frozenset(self.old))
        self.runtime.before = None
        self.executor = PlacementExecutor(self.configs)
        async def memory_changed(action, worker):
            if action == "start":
                await self.runtime.update_memory(worker, .9)
        self.runtime.before = memory_changed
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(self.runtime.members, set(self.old))
        self.assertNotEqual(result.status, "succeeded")

    async def test_retry_rejects_intervening_same_membership_restart(self):
        self.executor.startup_timeout_s = 2

        async def interrupt(action, worker):
            if action == "start" and worker == "large-0":
                raise asyncio.CancelledError()

        self.runtime.before = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        self.runtime.before = None
        loop = asyncio.get_running_loop()
        policy = {"reserve": self.rec.profile["memory_reserve"],
                  "models": self.executor.models, "deadline": loop.time() + 2}
        await self.runtime.command("start", "large-0", await self.runtime.snapshot(), **policy)
        await self.runtime.command("stop", "large-0", await self.runtime.snapshot(), **policy)
        before = list(self.runtime.actions)
        original = await self.runtime.snapshot()
        self.assertEqual((original.placement, original.workers), ("A", frozenset(self.old)))
        self.assertEqual(original.evidence["large-0"].generation, 1)
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertIn(result.status, {"rejected", "degraded"})
        self.assertEqual(self.runtime.actions, before)
        self.assertEqual((await self.runtime.snapshot()).workers, original.workers)

    async def test_restart_increments_worker_generation(self):
        configs = {name.upper(): load_config(f"configs/serving-{name}.json") for name in "abc"}
        memory = dict.fromkeys({w.id for cfg in configs.values() for w in cfg.workers}, .1)
        runtime = SimulatedRuntime(configs, "C", memory)
        stale = await runtime.snapshot()
        loop = asyncio.get_running_loop()
        models = {model.id for model in configs["C"].models.values()}

        async def command(action):
            state = await runtime.snapshot()
            await runtime.command(action, "large-0", state, reserve=.2, models=models,
                                  deadline=loop.time() + 5)

        await command("unroute")
        await command("stop")
        await command("start")
        await runtime.update_worker("large-0", state="running", ready=True)
        await command("route")
        current = await runtime.snapshot()
        self.assertEqual(current.workers, stale.workers)
        self.assertEqual(current.evidence["large-0"].generation, stale.evidence["large-0"].generation + 1)
        with self.assertRaisesRegex(ValueError, "stale worker generation or state"):
            await runtime.command("unroute", "large-0", stale, reserve=.2, models=models,
                                  deadline=loop.time() + 5)

    async def test_other_key_cannot_bypass_active_resource_group(self):
        cancelled = False
        async def interrupt(action, worker):
            nonlocal cancelled
            if action == "start" and not cancelled:
                cancelled = True
                raise asyncio.CancelledError()
        self.runtime.after = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        other = replace(self.rec, at_s=1)
        self.assertEqual((await self.executor.execute(other, self.runtime)).status, "rejected")
        self.runtime.after = None
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "succeeded")

    async def test_interruption_at_each_forward_command_reconciles(self):
        for action in ("start", "route", "unroute", "stop", "activate"):
            await self.asyncSetUp()
            interrupted = False
            async def interrupt(current, worker):
                nonlocal interrupted
                if current == action and not interrupted:
                    interrupted = True
                    raise asyncio.CancelledError()
            self.runtime.after = interrupt
            with self.assertRaises(asyncio.CancelledError):
                await self.executor.execute(self.rec, self.runtime)
            self.runtime.after = None
            result = await self.executor.execute(self.rec, self.runtime)
            self.assertEqual(result.status, "succeeded", action)
            self.assertEqual(result.workers, (await self.runtime.snapshot()).workers)

    async def test_shutdown_rechecks_inflight_and_routing_at_commit(self):
        async def work_arrives(action, worker):
            if action == "stop":
                await self.runtime.update_worker(worker, inflight=1)
        self.runtime.before = work_arrives
        self.executor.drain_timeout_s = .02
        self.executor.shutdown_timeout_s = .02
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertNotEqual(result.status, "succeeded")
        self.assertIn("large-1", self.runtime.members)
        self.assertNotIn(("stop", "large-1"), self.runtime.actions)
        self.assertEqual(result.workers, (await self.runtime.snapshot()).workers)

    async def test_unrelated_membership_is_not_reconciled_as_a_step(self):
        async def surprise(action, worker):
            if action == "route" and worker == "large-0":
                await self.runtime.update_worker("small-1", state="running", ready=True, routing=True)
                self.runtime.members.add("small-1")
        self.runtime.after = surprise
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertEqual(result.workers, frozenset(self.runtime.members))

    async def test_unsafe_compensation_degrades_with_actual_membership(self):
        async def change(action, worker):
            if action == "route" and worker == "large-0":
                await self.runtime.update_worker("small-0", generation=9)
        self.runtime.after = change
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertEqual(result.workers, frozenset(self.runtime.members))
        self.assertTrue(result.failed_compensation)

    async def test_safe_compensation_restores_original(self):
        async def fail(action, worker):
            if action == "start" and worker == "small-1":
                raise ValueError("startup failed")
        self.runtime.before = fail
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual(self.runtime.members, set(self.old))
        self.assertIn(("stop", "large-0"), self.runtime.actions)

    async def test_cached_rollback_rechecks_original_readiness(self):
        configs = {name.upper(): load_config(f"configs/serving-{name}.json") for name in "abc"}
        workers = {w.id for cfg in configs.values() for w in cfg.workers}
        runtime = FaultRuntime(configs, "C", dict.fromkeys(workers, .1))
        executor = PlacementExecutor(configs)
        original = {w.id for w in configs["C"].workers}
        after_add = tuple(sorted(original | {"small-1"}))
        target = tuple(sorted((original | {"small-1"}) - {"large-1"}))
        rec = Recommendation(
            1, 0, "C", "B", "recommend", "test", {}, {}, None,
            {"demand": "simulated", "capacity": "simulated", "memory": "simulated"},
            asdict(SHORT_EXPERIMENT),
            (Step("add", "small-1", 10, tuple(sorted(original)), after_add),
             Step("remove", "large-1", 10, after_add, target)), 0, History())

        async def fail_stop(action, worker):
            if action == "stop" and worker == "large-1":
                raise ValueError("shutdown failed")

        runtime.before = fail_stop
        result = await executor.execute(rec, runtime)
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "C", frozenset(original)))
        await runtime.update_worker("large-0", routing=False)
        cached = await executor.execute(rec, runtime)
        self.assertEqual(cached.status, "rejected")
        self.assertEqual(executor.events[-1]["event"], "placement_rejected")

    async def test_blocked_observation_cannot_mutate_after_timeout(self):
        blocked = asyncio.Event()
        async def hold():
            if "large-0" in self.runtime.members:
                await blocked.wait()
        self.runtime.read = hold
        self.executor.ttl_s = .02
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertIsNone(result.workers)
        blocked.set()
        await asyncio.sleep(0)
        self.assertEqual(self.runtime.placement, "A")
        self.assertNotIn("small-1", self.runtime.members)

    async def test_initial_observation_timeout_emits_timeout_event(self):
        self.executor.ttl_s = .02

        async def block():
            await asyncio.Event().wait()

        self.runtime.read = block
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "rejected")
        self.assertTrue(any(event["event"] == "placement_timeout" and event["phase"] == "observation"
                            for event in self.executor.events))

    async def test_terminal_observation_timeout_emits_timeout_event(self):
        reads_after_activation = 0
        self.executor.shutdown_timeout_s = .2

        async def block_terminal_read():
            nonlocal reads_after_activation
            if self.runtime.placement == "B":
                reads_after_activation += 1
                if reads_after_activation == 2:
                    await asyncio.Event().wait()

        self.runtime.read = block_terminal_read
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertTrue(any(event["event"] == "placement_timeout" and
                            event["phase"] == "terminal_verification" for event in self.executor.events))

    async def test_interrupted_activation_retry_observation_keeps_deadline(self):
        interrupted = False

        async def interrupt_after_commit(action, worker):
            nonlocal interrupted
            if action == "activate" and worker == "B" and not interrupted:
                interrupted = True
                raise asyncio.CancelledError()

        self.runtime.after = interrupt_after_commit
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        record = next(iter(self.executor.journal.values()))
        activation = ("forward", len(self.rec.transition), "activation")
        record.deadlines[activation] = asyncio.get_running_loop().time() - 1

        blocked = asyncio.Event()

        async def block_retry_observation():
            await blocked.wait()

        self.runtime.read = block_retry_observation
        self.executor.shutdown_timeout_s = .02
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertIsNone(result.placement)
        self.assertIsNone(result.workers)
        blocked.set()

    async def test_expired_no_intent_reads_reconcile_without_resuming_forward(self):
        for stage in ("first_step", "pre_activation", "terminal"):
            with self.subTest(stage=stage):
                await self.asyncSetUp()
                interrupted = False

                async def interrupt_read():
                    nonlocal interrupted
                    record = next(iter(self.executor.journal.values()), None)
                    if not interrupted and record and record.intent is None:
                        first = record.index == 0 and ("forward", 0, "startup") in record.deadlines
                        activation = record.index == len(self.rec.transition) and (
                            "forward", len(self.rec.transition), "activation") in record.deadlines
                        if (stage == "first_step" and first or
                                stage == "pre_activation" and activation and self.runtime.placement == "A" or
                                stage == "terminal" and activation and self.runtime.placement == "B"):
                            interrupted = True
                            raise asyncio.CancelledError()

                self.runtime.read = interrupt_read
                with self.assertRaises(asyncio.CancelledError):
                    await self.executor.execute(self.rec, self.runtime)
                record = next(iter(self.executor.journal.values()))
                self.assertIsNone(record.intent)
                phase = "startup" if stage == "first_step" else "activation"
                index = 0 if stage == "first_step" else len(self.rec.transition)
                record.deadlines[("forward", index, phase)] = asyncio.get_running_loop().time() - 1
                actions = list(self.runtime.actions)
                self.executor.shutdown_timeout_s = .02
                self.runtime.read = lambda: asyncio.Event().wait()
                unknown = await self.executor.execute(self.rec, self.runtime)
                self.assertEqual((unknown.status, unknown.placement, unknown.workers),
                                 ("degraded", None, None))
                self.assertEqual(self.runtime.actions, actions)
                self.runtime.read = None
                result = await self.executor.execute(self.rec, self.runtime)
                state = await self.runtime.snapshot()
                expected = "failed" if stage == "first_step" else "rolled_back"
                self.assertEqual((result.status, result.placement, result.workers),
                                 (expected, "A", frozenset(self.old)))
                self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
                commands = list(self.runtime.actions)
                self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, expected)
                self.assertEqual(self.runtime.actions, commands)

    async def test_expired_interrupted_forward_phases_compensate(self):
        for action, boundary, expected in (("start", "before", "failed"),
                                           ("start", "after", "rolled_back"),
                                           ("stop", "after", "rolled_back"),
                                           ("activate", "before", "rolled_back"),
                                           ("activate", "after", "rolled_back")):
            with self.subTest(action=action, boundary=boundary):
                await self.asyncSetUp()
                self.executor.startup_timeout_s = 1
                self.executor.drain_timeout_s = 1
                self.executor.shutdown_timeout_s = 1
                interrupted = False

                async def interrupt(current, worker):
                    nonlocal interrupted
                    if current == action and not interrupted:
                        interrupted = True
                        raise asyncio.CancelledError()

                setattr(self.runtime, boundary, interrupt)
                with self.assertRaises(asyncio.CancelledError):
                    await self.executor.execute(self.rec, self.runtime)
                setattr(self.runtime, boundary, None)
                record = next(iter(self.executor.journal.values()))
                record.deadlines[record.intent[:3]] = asyncio.get_running_loop().time() - 1
                result = await self.executor.execute(self.rec, self.runtime)
                state = await self.runtime.snapshot()
                self.assertEqual((result.status, result.placement, result.workers),
                                 (expected, "A", frozenset(self.old)))
                self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
                self.assertEqual(self.runtime.actions.count((action, "B" if action == "activate" else
                                                             "large-0" if action == "start" else "large-1")),
                                 0 if boundary == "before" else 1)

    async def test_retry_with_noncanonical_path_restores_recorded_origin(self):
        self.executor.startup_timeout_s = 1

        async def interrupt(action, worker):
            if action == "start" and worker == "large-0":
                raise asyncio.CancelledError()

        self.runtime.after = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        self.runtime.after = None
        await self.runtime.update_memory("small-1", .9)
        record = next(iter(self.executor.journal.values()))
        record.deadlines[record.intent[:3]] = asyncio.get_running_loop().time() - 1
        result = await self.executor.execute(self.rec, self.runtime)
        state = await self.runtime.snapshot()
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual((state.placement, state.workers), (result.placement, result.workers))

    async def test_expired_wait_and_compensation_resume_only_rollback(self):
        self.executor.startup_timeout_s = 1
        self.executor.shutdown_timeout_s = 1
        self.runtime.provide_readiness = False
        task = asyncio.create_task(self.executor.execute(self.rec, self.runtime))
        while not self.executor.journal or next(iter(self.executor.journal.values())).intent != ("forward", 0, "startup", "wait"):
            await asyncio.sleep(.001)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        record = next(iter(self.executor.journal.values()))
        record.deadlines[record.intent[:3]] = asyncio.get_running_loop().time() - 1
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.workers), ("rolled_back", frozenset(self.old)))
        self.assertEqual((await self.runtime.snapshot()).workers, result.workers)

        await self.asyncSetUp()
        self.executor.startup_timeout_s = 1
        self.executor.shutdown_timeout_s = 1
        interrupted = False

        async def after(action, worker):
            nonlocal interrupted
            if action == "activate" and worker == "B":
                raise ValueError("activation acknowledgement lost")
            if action == "start" and worker == "large-1" and not interrupted:
                interrupted = True
                raise asyncio.CancelledError()

        self.runtime.after = after
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        self.runtime.after = None
        record = next(iter(self.executor.journal.values()))
        record.deadlines[("rollback", 2, "startup", 0)] = asyncio.get_running_loop().time() - 1
        expired = record.deadlines[("rollback", 2, "startup", 0)]
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual((await self.runtime.snapshot()).workers, result.workers)
        self.assertEqual(self.runtime.actions.count(("start", "large-1")), 1)
        self.assertEqual(record.deadlines[("rollback", 2, "startup", 0)], expired)
        self.assertGreater(record.deadlines[("rollback", 2, "startup", 1)], expired)

    async def test_expired_recovery_read_failure_preserves_unknown_intent(self):
        self.executor.startup_timeout_s = 1
        self.executor.shutdown_timeout_s = .02

        async def interrupt(action, worker):
            if action == "start":
                raise asyncio.CancelledError()

        self.runtime.after = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        self.runtime.after = None
        committed = list(self.runtime.actions)
        record = next(iter(self.executor.journal.values()))
        record.deadlines[record.intent[:3]] = asyncio.get_running_loop().time() - 1

        async def blocked():
            await asyncio.Event().wait()

        self.runtime.read = blocked
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.placement, result.workers), ("degraded", None, None))
        self.assertEqual(self.runtime.actions, committed)
        self.runtime.read = None
        restored = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((restored.status, restored.placement, restored.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual((await self.runtime.snapshot()).workers, restored.workers)

    async def test_failed_drain_reads_share_one_recovery_budget(self):
        self.executor.drain_timeout_s = .15
        self.executor.shutdown_timeout_s = .15
        reads = 0

        async def slow_read():
            nonlocal reads
            reads += 1
            await asyncio.sleep(.10)

        async def fail_after_unroute(action, worker):
            if action == "unroute" and worker == "large-1":
                self.runtime.read = slow_read
                raise ValueError("unroute acknowledgement lost")

        self.runtime.after = fail_after_unroute
        before = asyncio.get_running_loop().time()
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertLess(asyncio.get_running_loop().time() - before, .5)
        self.assertEqual((result.status, result.placement, result.workers), ("degraded", None, None))
        self.assertEqual(reads, 2)
        self.assertIn(("unroute", "large-1"), self.runtime.actions)
        self.runtime.after = self.runtime.read = None
        self.executor.drain_timeout_s = self.executor.shutdown_timeout_s = 1
        restored = await self.executor.execute(self.rec, self.runtime)
        state = await self.runtime.snapshot()
        self.assertEqual((restored.status, restored.placement, restored.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual((state.placement, state.workers), (restored.placement, restored.workers))

    async def test_blocked_command_is_cancelled_before_mutation(self):
        gate = asyncio.Event()
        async def hold(action, worker):
            if action == "start":
                await gate.wait()
        self.runtime.before = hold
        self.executor.startup_timeout_s = .02
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.workers), ("failed", frozenset(self.old)))
        self.assertFalse(any(event["event"] == "placement_rollback" for event in self.executor.events))
        gate.set()
        await asyncio.sleep(0)
        self.assertEqual(self.runtime.members, set(self.old))

    async def test_unexpired_start_retry_retains_committed_mutation_during_readiness_wait(self):
        self.executor.startup_timeout_s = .2
        self.runtime.provide_readiness = False

        async def interrupt(action, worker):
            if action == "start" and worker == "large-0":
                raise asyncio.CancelledError()

        self.runtime.after = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        self.runtime.after = None
        result = await self.executor.execute(self.rec, self.runtime)
        state = await self.runtime.snapshot()
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
        self.assertEqual(self.runtime.actions.count(("start", "large-0")), 1)
        self.assertIn(("stop", "large-0"), self.runtime.actions)

    async def test_unexpired_unroute_retry_retains_committed_mutation_during_drain(self):
        configs = {name: load_config(f"configs/serving-{name.lower()}.json") for name in "BD"}
        runtime = FaultRuntime(configs, "B", dict.fromkeys(
            {worker.id for config in configs.values() for worker in config.workers}, .1))
        executor = PlacementExecutor(configs, drain_timeout_s=.2)
        original = frozenset({"large-0", "small-0", "small-1"})
        rec = replace(self.rec, current="B", candidate="D", transition=(
            Step("remove", "small-1", 10, tuple(sorted(original)), ("large-0", "small-0")),))

        async def interrupt(action, worker):
            if action == "unroute" and worker == "small-1":
                await runtime.update_worker(worker, inflight=1)
                raise asyncio.CancelledError()

        runtime.after = interrupt
        with self.assertRaises(asyncio.CancelledError):
            await executor.execute(rec, runtime)
        runtime.after = None
        result = await executor.execute(rec, runtime)
        state = await runtime.snapshot()
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "B", original))
        self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
        self.assertEqual(runtime.actions.count(("unroute", "small-1")), 1)
        self.assertIn(("route", "small-1"), runtime.actions)

    async def test_readiness_precedes_route_and_timeout_keeps_deadline(self):
        self.runtime.provide_readiness = False
        self.executor.startup_timeout_s = .02
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertNotEqual(result.status, "succeeded")
        self.assertNotIn(("route", "large-0"), self.runtime.actions)
        self.assertNotIn("large-0", self.runtime.members)
        self.assertEqual(result.workers, frozenset(self.old))
        self.assertTrue(self.executor.journal)
        self.assertTrue(any(event["event"] == "placement_timeout" and
                            event["phase"] == "startup" and event["worker"] == "large-0"
                            for event in self.executor.events))
        self.assertEqual(result.status, "rolled_back")

    async def test_expired_rollback_phase_still_reports_actual_membership(self):
        async def stall_stop(action, worker):
            if action == "start" and worker == "small-1":
                raise ValueError("startup failed")
            if action == "stop" and worker == "large-0":
                await asyncio.Event().wait()
        self.runtime.before = stall_stop
        self.executor.shutdown_timeout_s = .02
        self.executor.ttl_s = .1
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertEqual(result.workers, frozenset({"large-0", "large-1", "small-0"}))
        self.assertEqual(result.workers, frozenset(self.runtime.members))
        self.assertIn("large-0", result.failed_compensation)
        self.assertEqual(result.last_verified.workers, result.workers)

    async def test_interrupted_compensation_reconciles_reverse_lifecycle(self):
        failed = False
        interrupted = False
        async def before(action, worker):
            nonlocal failed
            if action == "start" and worker == "small-1" and not failed:
                failed = True
                raise ValueError("startup failed")
        async def after(action, worker):
            nonlocal interrupted
            if failed and action == "stop" and worker == "large-0" and not interrupted:
                interrupted = True
                raise asyncio.CancelledError()
        self.runtime.before = before
        self.runtime.after = after
        with self.assertRaises(asyncio.CancelledError):
            await self.executor.execute(self.rec, self.runtime)
        self.runtime.after = None
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.workers), ("rolled_back", frozenset(self.old)))
        self.assertEqual(self.runtime.members, set(self.old))

    async def test_resource_change_rejects_route_at_commit(self):
        async def change(action, worker):
            if action == "route" and worker == "large-0":
                await self.runtime.update_memory("large-0", .8)
        self.runtime.before = change
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertNotEqual(result.status, "succeeded")
        self.assertNotIn(("route", "large-0"), self.runtime.actions)
        self.assertEqual(result.workers, frozenset(self.runtime.members))

    async def test_concurrent_layouts_share_resource_lock(self):
        paused = asyncio.Event()
        release = asyncio.Event()
        async def pause(action, worker):
            if action == "start" and worker == "large-0":
                paused.set()
                await release.wait()
        self.runtime.before = pause
        first = asyncio.create_task(self.executor.execute(self.rec, self.runtime))
        await paused.wait()
        second = asyncio.create_task(self.executor.execute(replace(self.rec, at_s=1), self.runtime))
        await asyncio.sleep(0)
        self.assertFalse(second.done())
        release.set()
        self.assertEqual((await first).status, "succeeded")
        self.assertEqual((await second).status, "rejected")

    async def test_late_virtual_clock_deadline_is_not_accepted(self):
        loop = asyncio.get_running_loop()
        previous = loop.time
        now = previous()
        loop.time = lambda: now
        try:
            executor = PlacementExecutor(self.configs, clock=loop.time, startup_timeout_s=2)
            runtime = FaultRuntime(self.configs, "A", dict.fromkeys(self.runtime.workers, .1), clock=loop.time)
            async def advance(action, worker):
                nonlocal now
                if action == "start":
                    now += 3
            runtime.before = advance
            result = await executor.execute(self.rec, runtime)
            self.assertNotEqual(result.status, "succeeded")
            self.assertEqual(runtime.members, set(self.old))
        finally:
            loop.time = previous

    async def test_terminal_and_cached_success_require_target_readiness(self):
        async def lose_readiness(action, worker):
            if action == "activate" and worker == "B":
                await self.runtime.update_worker("small-1", ready=False, routing=False)
        self.runtime.after = lose_readiness
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertNotEqual(result.status, "succeeded")
        self.assertEqual(self.runtime.placement, "A")
        await self.asyncSetUp()
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "succeeded")
        await self.runtime.update_worker("small-1", ready=False, routing=False)
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "rejected")
        self.assertEqual(self.executor.events[-1]["event"], "placement_rejected")

    async def test_post_commit_start_error_is_rolled_back(self):
        failed = False

        async def fail_after_start(action, worker):
            nonlocal failed
            if action == "start" and worker == "large-0" and not failed:
                failed = True
                raise ValueError("start acknowledgement lost")

        self.runtime.after = fail_after_start
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual(self.runtime.members, set(self.old))

    async def test_transient_recovery_read_after_start_commit_restores_original(self):
        fail_read = False

        async def after(action, worker):
            nonlocal fail_read
            if action == "start" and worker == "large-0":
                fail_read = True
                raise ValueError("start acknowledgement lost")

        async def read():
            nonlocal fail_read
            if fail_read:
                fail_read = False
                raise ValueError("transient snapshot failure")

        self.runtime.after = after
        self.runtime.read = read
        result = await self.executor.execute(self.rec, self.runtime)
        state = await self.runtime.snapshot()
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
        self.assertIn(("stop", "large-0"), self.runtime.actions)

    async def test_transient_recovery_read_before_start_commit_fails_cleanly(self):
        fail_read = False

        async def before(action, worker):
            nonlocal fail_read
            if action == "start" and worker == "large-0":
                fail_read = True
                raise ValueError("start rejected")

        async def read():
            nonlocal fail_read
            if fail_read:
                fail_read = False
                raise ValueError("transient snapshot failure")

        self.runtime.before = before
        self.runtime.read = read
        result = await self.executor.execute(self.rec, self.runtime)
        state = await self.runtime.snapshot()
        self.assertEqual((result.status, result.placement, result.workers),
                         ("failed", "A", frozenset(self.old)))
        self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
        self.runtime.before = None
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "failed")
        self.assertEqual((await self.executor.execute(replace(self.rec, at_s=1), self.runtime)).status,
                         "succeeded")

    async def test_expired_start_acknowledgement_still_reports_rollback(self):
        loop = asyncio.get_running_loop()
        previous = loop.time
        now = previous()
        loop.time = lambda: now
        try:
            executor = PlacementExecutor(self.configs, clock=loop.time, startup_timeout_s=2)
            runtime = FaultRuntime(self.configs, "A", dict.fromkeys(self.runtime.workers, .1), clock=loop.time)
            failed = False

            async def expire_after_start(action, worker):
                nonlocal now, failed
                if action == "start" and worker == "large-0" and not failed:
                    failed = True
                    now += 3
                    raise ValueError("start acknowledgement expired")

            runtime.after = expire_after_start
            result = await executor.execute(self.rec, runtime)
            state = await runtime.snapshot()
            self.assertEqual((result.status, result.placement, result.workers),
                             ("rolled_back", "A", frozenset(self.old)))
            self.assertEqual((state.placement, state.workers), (result.placement, result.workers))
            self.assertIn(("start", "large-0"), runtime.actions)
            self.assertIn(("stop", "large-0"), runtime.actions)
        finally:
            loop.time = previous

    async def test_committed_activation_failure_reverses_placement(self):
        once = True
        async def fail_after_commit(action, worker):
            nonlocal once
            if action == "activate" and worker == "B" and once:
                once = False
                raise ValueError("activation acknowledgement lost")
        self.runtime.after = fail_after_commit
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual((result.status, result.placement, result.workers),
                         ("rolled_back", "A", frozenset(self.old)))
        self.assertIn(("activate", "A"), self.runtime.actions)
        self.assertFalse(next(iter(self.executor.journal.values())).activation_pending)

    async def test_read_after_start_respects_startup_deadline(self):
        blocked = asyncio.Event()
        async def read():
            if "large-0" in self.runtime.members:
                await blocked.wait()
        self.runtime.read = read
        self.executor.startup_timeout_s = .02
        self.executor.drain_timeout_s = .02
        self.executor.shutdown_timeout_s = .02
        self.executor.ttl_s = .04
        before = asyncio.get_running_loop().time()
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertLess(asyncio.get_running_loop().time() - before, .4)
        self.assertNotEqual(result.status, "succeeded")
        blocked.set()

    async def test_partial_resource_refresh_does_not_refresh_other_workers(self):
        self.runtime.memory_at["small-0"] -= 31
        await self.runtime.update_memory("large-0", .1)
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "rejected")
        self.assertEqual(self.runtime.members, set(self.old))
        self.assertEqual(self.executor.events[-1]["event"], "placement_rejected")

    async def test_all_rejection_and_degraded_paths_emit_events(self):
        self.runtime.memory_at["small-0"] -= 31
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "rejected")
        self.assertEqual(self.executor.events[-1]["event"], "placement_rejected")
        await self.asyncSetUp()
        self.executor.clock = lambda: asyncio.get_running_loop().time() + 1
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "rejected")
        self.assertEqual(self.executor.events[-1]["event"], "placement_rejected")
        await self.asyncSetUp()
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "succeeded")
        current_generation = (await self.runtime.snapshot()).evidence["small-1"].generation
        await self.runtime.update_worker("small-1", generation=current_generation + 1)
        self.assertEqual((await self.executor.execute(self.rec, self.runtime)).status, "rejected")
        self.assertEqual(self.executor.events[-1]["event"], "placement_rejected")
        await self.asyncSetUp()
        async def unreadable(action, worker):
            if action == "start":
                async def block():
                    await asyncio.Event().wait()
                self.runtime.read = block
        self.runtime.after = unreadable
        self.executor.ttl_s = .02
        result = await self.executor.execute(self.rec, self.runtime)
        self.assertEqual(result.status, "degraded")
        self.assertEqual(self.executor.events[-1]["event"], "placement_degraded")

    async def test_all_recommendation_fields_validate_before_mutation(self):
        malformed = (replace(self.rec, scores=["x"]),
                     replace(self.rec, rejected={"B": 12}),
                     replace(self.rec, demand_rps={"large": -1}),
                     replace(self.rec, provenance={"memory": []}),
                     replace(self.rec, transition_lost_requests=-1),
                     replace(self.rec, history=replace(self.rec.history, consecutive=-1)),
                     replace(self.rec, history=replace(self.rec.history, ewma={"large": float("nan")})),
                     replace(self.rec, profile={**self.rec.profile, "max_age_s": -1}),
                     replace(self.rec, profile={**self.rec.profile, "name": 3}))
        for rec in malformed:
            with self.subTest(rec=rec):
                self.assertEqual((await self.executor.execute(rec, self.runtime)).status, "rejected")
        self.assertEqual(self.runtime.members, set(self.old))
        self.assertEqual(self.executor.journal, {})


if __name__ == "__main__":
    unittest.main()
