"""Simulation acceptance: declared layouts and fault injection through async adapters."""

import asyncio
from dataclasses import asdict, replace
import unittest

from src.placement_executor import PlacementExecutor
from src.placement_planner import History, Recommendation, SHORT_EXPERIMENT, Snapshot, Step, plan
from src.serving_config import load_config
from tests.test_placement_executor import FaultRuntime


# Independent layout oracle from the A-D serving configuration contract.
MEMBERS = {
    "A": frozenset({"small-0", "large-1"}),
    "B": frozenset({"small-0", "large-0", "small-1"}),
    "C": frozenset({"small-0", "large-0", "large-1"}),
    "D": frozenset({"small-0", "large-0"}),
}
# All moves fit with explicitly synthetic .1-per-worker memory evidence.
PATHS = {
    ("A", "B"): (("add", "large-0"), ("add", "small-1"), ("remove", "large-1")),
    ("A", "C"): (("add", "large-0"),),
    ("A", "D"): (("add", "large-0"), ("remove", "large-1")),
    ("B", "A"): (("add", "large-1"), ("remove", "large-0"), ("remove", "small-1")),
    ("B", "C"): (("add", "large-1"), ("remove", "small-1")),
    ("B", "D"): (("remove", "small-1"),),
    ("C", "A"): (("remove", "large-0"),),
    ("C", "B"): (("add", "small-1"), ("remove", "large-1")),
    ("C", "D"): (("remove", "large-1"),),
    ("D", "A"): (("add", "large-1"), ("remove", "large-0")),
    ("D", "B"): (("add", "small-1"),),
    ("D", "C"): (("add", "large-1"),),
}


def recommendation(origin, target):
    members = MEMBERS[origin]
    steps = []
    for action, worker in PATHS[origin, target]:
        after = members | {worker} if action == "add" else members - {worker}
        steps.append(Step(action, worker, 10, tuple(sorted(members)), tuple(sorted(after))))
        members = after
    return Recommendation(
        1, 30, origin, target, "recommend", "synthetic transition acceptance", {}, {}, None,
        {"demand": "simulated", "capacity": "simulated", "memory": "simulated"},
        asdict(SHORT_EXPERIMENT), tuple(steps), 0, History())


class PlacementExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.configs = {name: load_config(f"configs/serving-{name.lower()}.json") for name in MEMBERS}
        self.memory = dict.fromkeys({"small-0", "small-1", "large-0", "large-1"}, .1)

    async def assert_confirmed(self, result, runtime, placement, status="succeeded"):
        observed = await runtime.snapshot()
        self.assertEqual((result.status, result.placement, result.workers),
                         (status, placement, MEMBERS[placement]))
        self.assertEqual((observed.placement, observed.workers), (placement, MEMBERS[placement]))
        self.assertEqual(result.last_verified.evidence, observed.evidence)
        self.assertEqual(result.last_verified.memory, observed.memory)
        for worker in MEMBERS[placement]:
            evidence = observed.evidence[worker]
            self.assertEqual((evidence.state, evidence.ready, evidence.routing), ("running", True, True))

    async def test_real_planner_recommendation_uses_separate_runtime_time(self):
        models = [model.id for model in self.configs["A"].models.values()]
        workers = {w.id: w for cfg in self.configs.values() for w in cfg.workers}
        history = History()
        for at_s in (10, 20, 30):
            sample = Snapshot(
                1, at_s, at_s, dict(zip(models, (1.5, .05))), dict.fromkeys(models, 100), at_s,
                {id: .7 if w.model == models[0] else .45 for id, w in workers.items()}, "simulated",
                dict.fromkeys(workers, True), self.memory, at_s, "simulated", shared_gpu_factor=.7)
            rec = plan(self.configs, "A", sample, history)
            history = rec.history
        self.assertEqual((rec.action, rec.candidate, rec.at_s), ("recommend", "B", 30))
        runtime = FaultRuntime(self.configs, "A", self.memory)
        executor = PlacementExecutor(self.configs)
        result = await executor.execute(rec, runtime)
        await self.assert_confirmed(result, runtime, "B")
        self.assertNotEqual(result.last_verified.observed_at, rec.at_s)
        terminal = executor.events[-1]
        self.assertEqual((terminal["event"], frozenset(terminal["workers"])),
                         ("placement_succeeded", MEMBERS["B"]))
        commands = list(runtime.actions)
        await runtime.update_memory("small-0", .2)
        cached = await executor.execute(rec, runtime)
        await self.assert_confirmed(cached, runtime, "B")
        self.assertEqual(runtime.actions, commands)
        self.assertEqual(cached.last_verified.memory["small-0"], .2)

    async def test_all_declared_transitions_and_unsafe_resource_rejections(self):
        for origin, target in PATHS:
            for feasible in (True, False):
                with self.subTest(origin=origin, target=target, feasible=feasible):
                    memory = self.memory if feasible else dict.fromkeys(self.memory, .9)
                    runtime = FaultRuntime(self.configs, origin, memory)
                    executor = PlacementExecutor(self.configs)
                    result = await executor.execute(recommendation(origin, target), runtime)
                    if feasible:
                        await self.assert_confirmed(result, runtime, target)
                    else:
                        self.assertEqual(result.status, "rejected")
                        self.assertEqual(runtime.actions, [])
                        self.assertEqual((await runtime.snapshot()).workers, MEMBERS[origin])
                        self.assertEqual(executor.events[-1]["event"], "placement_rejected")

    async def test_cancellation_before_and_after_every_forward_commit(self):
        # Includes both starts/routes, draining, stop, and placement activation.
        for boundary in ("before", "after"):
            for ordinal in range(7):
                with self.subTest(boundary=boundary, ordinal=ordinal):
                    runtime = FaultRuntime(self.configs, "A", self.memory)
                    executor = PlacementExecutor(self.configs)
                    rec = recommendation("A", "B")
                    calls = 0

                    async def interrupt(action, worker):
                        nonlocal calls
                        calls += 1
                        if calls == ordinal + 1:
                            raise asyncio.CancelledError()

                    setattr(runtime, boundary, interrupt)
                    with self.assertRaises(asyncio.CancelledError):
                        await executor.execute(rec, runtime)
                    committed = list(runtime.actions)
                    conflict = await executor.execute(replace(rec, at_s=40), runtime)
                    self.assertEqual(conflict.status, "rejected")
                    self.assertEqual(runtime.actions, committed)
                    setattr(runtime, boundary, None)
                    result = await executor.execute(rec, runtime)
                    await self.assert_confirmed(result, runtime, "B")
                    # Each lifecycle commit must happen only once across retries.
                    self.assertEqual(len(runtime.actions), len(set(runtime.actions)))

    async def test_cancellation_before_and_after_every_compensation_commit(self):
        # Lose the forward activation acknowledgement, then interrupt each inverse
        # commit, including restarting the removed replica and inverse activation.
        inverse = [("start", "large-1"), ("route", "large-1"),
                   ("unroute", "small-1"), ("stop", "small-1"),
                   ("unroute", "large-0"), ("stop", "large-0"), ("activate", "A")]
        for boundary in ("before", "after"):
            for interrupted_command in inverse:
                with self.subTest(boundary=boundary, command=interrupted_command):
                    runtime = FaultRuntime(self.configs, "A", self.memory)
                    executor = PlacementExecutor(self.configs)
                    rec = recommendation("A", "B")
                    failing = False
                    interrupted = False

                    async def before(action, worker):
                        nonlocal interrupted
                        if (failing and boundary == "before" and not interrupted
                                and (action, worker) == interrupted_command):
                            interrupted = True
                            raise asyncio.CancelledError()

                    async def after(action, worker):
                        nonlocal failing, interrupted
                        if (action, worker) == ("activate", "B"):
                            failing = True
                            raise ValueError("activation acknowledgement lost")
                        if (failing and boundary == "after" and not interrupted
                                and (action, worker) == interrupted_command):
                            interrupted = True
                            raise asyncio.CancelledError()

                    runtime.before, runtime.after = before, after
                    with self.assertRaises(asyncio.CancelledError):
                        await executor.execute(rec, runtime)
                    runtime.before = runtime.after = None
                    result = await executor.execute(rec, runtime)
                    await self.assert_confirmed(result, runtime, "A", "rolled_back")
                    for command in inverse:
                        self.assertEqual(runtime.actions.count(command), 1, command)
                    commands = list(runtime.actions)
                    await self.assert_confirmed(await executor.execute(rec, runtime), runtime, "A", "rolled_back")
                    self.assertEqual(runtime.actions, commands)


if __name__ == "__main__":
    unittest.main()
