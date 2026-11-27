import unittest
from dataclasses import replace

from src.placement_executor import PlacementExecutor, RuntimeSnapshot
from src.placement_planner import Recommendation, Step, History
from src.serving_config import load_config


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.configs = {name: load_config(f"configs/serving-{name}.json") for name in "ab"}
        a, b = self.configs["a"], self.configs["b"]
        old = tuple(sorted(w.id for w in a.workers))
        new = tuple(sorted(w.id for w in b.workers))
        added = sorted(set(new) - set(old))
        self.rec = Recommendation(1, 0, "a", "a", "recommend", "test", {}, {}, None, {}, {},
                                  (), 0, History())
        workers = {w.id: w for c in self.configs.values() for w in c.workers}
        self.snapshot = RuntimeSnapshot("a", frozenset(old), frozenset(old), {w: .1 for w in workers}, 0)
        self.now = 1
        self.executor = PlacementExecutor(self.configs, clock=lambda: self.now)

    def test_simulated_add_and_idempotency(self):
        first = self.executor.execute(self.rec, self.snapshot)
        self.assertEqual(first.status, "succeeded")
        self.assertIs(self.executor.execute(self.rec, self.snapshot), first)
        self.assertTrue(self.executor.events[-1]["simulated"])

    def test_validation_and_readiness_reject_before_mutation(self):
        self.assertEqual(self.executor.execute(replace(self.rec, action="hold"), self.snapshot).status, "rejected")
        self.assertEqual(self.executor.execute(self.rec, replace(self.snapshot, ready=frozenset()),).status, "rejected")

    def test_snapshot_ttl_and_unknown_resources(self):
        self.now = 40
        self.assertEqual(self.executor.execute(self.rec, self.snapshot).reason, "stale runtime snapshot")
        self.now = 1
        self.assertEqual(self.executor.execute(self.rec, replace(self.snapshot, memory={})).reason, "unknown resource evidence")


if __name__ == "__main__":
    unittest.main()
