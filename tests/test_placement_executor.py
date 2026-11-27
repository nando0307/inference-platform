import unittest
from dataclasses import replace

from src.placement_executor import PlacementExecutor, RuntimeSnapshot
from src.placement_planner import Recommendation, Step, History
from src.serving_config import load_config


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.configs = {name.upper(): load_config(f"configs/serving-{name}.json") for name in "ab"}
        a, b = self.configs["A"], self.configs["B"]
        old = tuple(sorted(w.id for w in a.workers))
        new = tuple(sorted(w.id for w in b.workers))
        first = tuple(sorted(set(old) | {"large-0"}))
        second = tuple(sorted(set(first) | {"small-1"}))
        transition = (Step("add", "large-0", 10, old, first),
                      Step("add", "small-1", 10, first, second),
                      Step("remove", "large-1", 10, second, new))
        self.rec = Recommendation(1, 0, "A", "B", "recommend", "test", {}, {}, None, {}, {},
                                  transition, 0, History())
        workers = {w.id: w for c in self.configs.values() for w in c.workers}
        self.snapshot = RuntimeSnapshot("A", frozenset(old), frozenset(old), {w: .1 for w in workers}, 0)
        self.now = 1
        self.executor = PlacementExecutor(self.configs, clock=lambda: self.now)

    def test_simulated_add_and_idempotency(self):
        first = self.executor.execute(self.rec, self.snapshot)
        self.assertEqual(first.status, "succeeded")
        self.assertEqual(first.placement, "B")
        self.assertIs(self.executor.execute(self.rec, self.snapshot), first)
        self.assertTrue(self.executor.events[-1]["simulated"])

    def test_validation_and_readiness_reject_before_mutation(self):
        self.assertEqual(self.executor.execute(replace(self.rec, action="hold"), self.snapshot).status, "rejected")
        self.assertEqual(self.executor.execute(self.rec, replace(self.snapshot, ready=frozenset())).status, "rejected")
        self.assertEqual(self.executor.journal, {})

    def test_snapshot_ttl_and_invalid_resources(self):
        self.now = 40
        self.assertEqual(self.executor.execute(self.rec, self.snapshot).reason, "stale runtime snapshot")
        self.now = 1
        for memory in ({}, {**self.snapshot.memory, "small-0": float("nan")}):
            self.assertEqual(self.executor.execute(self.rec, replace(self.snapshot, memory=memory)).status, "rejected")
        self.assertEqual(self.executor.execute(self.rec, replace(self.snapshot, observed_at=2)).status, "rejected")

    def test_rejects_noop_and_noncanonical_configs(self):
        noop = replace(self.rec, candidate="A", transition=())
        self.assertEqual(self.executor.execute(noop, self.snapshot).status, "rejected")
        alias = PlacementExecutor({"a": self.configs["A"], "B": self.configs["B"]}, clock=lambda: self.now)
        self.assertEqual(alias.execute(self.rec, self.snapshot).status, "rejected")


if __name__ == "__main__":
    unittest.main()
