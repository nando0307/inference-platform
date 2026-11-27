import unittest
from dataclasses import replace
from threading import Event
from time import monotonic

from src.placement_executor import PlacementExecutor, RuntimeSnapshot, WorkerEvidence
from src.placement_planner import Recommendation, Step, History
from src.serving_config import load_config


class SimulatedObserver:
    def __init__(self, case):
        self.case = case

    def __call__(self):
        return self.case.evidence()

    def activate(self, name):
        self.case.runtime_placement = name


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.configs = {name.upper(): load_config(f"configs/serving-{name}.json") for name in "ab"}
        old = ("large-1", "small-0")
        first = ("large-0", "large-1", "small-0")
        second = ("large-0", "large-1", "small-0", "small-1")
        new = ("large-0", "small-0", "small-1")
        self.rec = Recommendation(1, 0, "A", "B", "recommend", "test", {}, {}, None, {}, {"memory_reserve": .2, "transition_step_s": 10},
                                  (Step("add", "large-0", 10, old, first),
                                   Step("add", "small-1", 10, first, second),
                                   Step("remove", "large-1", 10, second, new)), 0, History())
        self.now = 1
        self.executor = PlacementExecutor(self.configs, clock=lambda: self.now)
        self.ids = {w.id for c in self.configs.values() for w in c.workers}
        self.runtime_members = {"large-1", "small-0"}
        self.runtime_placement = "A"
        self.pending = []
        self.runtime_evidence = {id: WorkerEvidence(1, "running" if id in self.runtime_members else "stopped",
                                                    id in self.runtime_members, id in self.runtime_members, 0, self.now)
                                 for id in self.ids}
        self.observe = SimulatedObserver(self)

    def evidence(self):
        for action, id in self.pending:
            if action == "start":
                self.runtime_members.add(id)
                self.runtime_evidence[id] = WorkerEvidence(1, "running", True, True, 0, self.now)
            elif action == "drain":
                self.runtime_evidence[id] = replace(self.runtime_evidence[id], routing=False)
            else:
                self.runtime_members.remove(id)
                self.runtime_evidence[id] = WorkerEvidence(1, "stopped", False, False, 0, self.now)
        self.pending.clear()
        evidence = {id: replace(ev, observed_at=self.now) for id, ev in self.runtime_evidence.items()}
        for id in self.ids:
            phase = self.executor.phase.get(id)
            ev = self.runtime_evidence[id]
            if phase in {"starting", "restarting"} and (ev.state != "running" or not ev.routing):
                self.pending.append(("start", id))
            elif phase == "draining" and ev.routing:
                self.pending.append(("drain", id))
            elif phase == "stopping" and ev.state != "stopped":
                self.pending.append(("stop", id))
        return RuntimeSnapshot(self.runtime_placement, frozenset(self.runtime_members), evidence,
                               dict.fromkeys(self.ids, .1), self.now, self.now)

    def test_transition_idempotency_and_conflict(self):
        first = self.executor.execute(self.rec, self.observe)
        self.assertEqual((first.status, first.placement, first.workers),
                         ("succeeded", "B", frozenset({"large-0", "small-0", "small-1"})))
        self.assertEqual(self.runtime_members, set(first.workers))
        self.assertEqual(self.runtime_placement, "B")
        self.assertIs(self.executor.execute(self.rec, self.observe), first)
        other = replace(self.rec, candidate="A")
        self.assertEqual(self.executor.execute(other, self.observe).status, "rejected")
        self.assertTrue(all("worker" in event and "simulated" in event for event in self.executor.events))
        self.assertIn("placement_draining", [event["event"] for event in self.executor.events])

    def test_validation_of_schema_membership_and_evidence(self):
        self.assertEqual(self.executor.execute(replace(self.rec, candidate="A", transition=()), self.observe).status, "rejected")
        self.assertEqual(self.executor.execute(replace(self.rec, action="hold"), self.observe).status, "rejected")
        alias = PlacementExecutor({"a": self.configs["A"], "B": self.configs["B"]}, clock=lambda: self.now)
        self.assertEqual(alias.execute(self.rec, self.observe).status, "rejected")
        for changed in (lambda s: replace(s, memory={**s.memory, "small-0": float("nan")}),
                        lambda s: replace(s, observed_at=self.now + 1),
                        lambda s: replace(s, evidence={**s.evidence, "small-0": replace(s.evidence["small-0"], ready=False)})):
            self.assertEqual(self.executor.execute(self.rec, lambda: changed(self.evidence())).status, "rejected")
        self.assertEqual(self.executor.journal, {})

    def test_drain_timeout_and_safe_rollback(self):
        self.executor.drain_timeout_s = .3
        def busy():
            s = self.evidence()
            if self.executor.phase.get("large-1") == "draining":
                self.now += .2
                ev = s.evidence["large-1"]
                return replace(s, evidence={**s.evidence, "large-1": replace(ev, inflight=1)})
            return s
        result = self.executor.execute(self.rec, busy)
        self.assertEqual(result.status, "rolled_back")
        self.assertEqual(result.workers, frozenset({"small-0", "large-1"}))
        self.assertIn("placement_stopping", [e["event"] for e in self.executor.events])
        self.assertIn("placement_timeout", [e["event"] for e in self.executor.events])

    def test_stale_per_step_evidence_degrades_when_compensation_is_unsafe(self):
        def changing():
            s = self.evidence()
            if "large-0" in self.runtime_members:
                ev = s.evidence["large-1"]
                return replace(s, evidence={**s.evidence, "large-1": replace(ev, generation=2)})
            return s
        result = self.executor.execute(self.rec, changing)
        self.assertEqual(result.status, "degraded")
        self.assertIn("large-0", result.workers)
        self.assertTrue(result.failed_compensation)

    def test_interrupted_after_step_reconciles_membership(self):
        called = False
        def interrupted():
            nonlocal called
            s = self.evidence()
            if "large-0" in self.runtime_members and not called:
                called = True
                raise KeyboardInterrupt()
            return s
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, interrupted)
        self.assertEqual(self.executor.execute(self.rec, self.observe).status, "succeeded")

    def test_interrupted_start_retries_from_journal(self):
        called = False
        def interrupted():
            nonlocal called
            if self.executor.phase.get("large-0") == "starting" and not called:
                called = True
                raise KeyboardInterrupt()
            return self.evidence()
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, interrupted)
        self.assertEqual(self.executor.execute(self.rec, self.observe).status, "succeeded")
        self.assertIn("placement_reconcile", [e["event"] for e in self.executor.events])

    def test_canonical_path_and_fresh_memory(self):
        steps = self.rec.transition
        swapped = (Step("add", "small-1", 10, steps[0].available_before,
                        ("large-1", "small-0", "small-1")),
                   Step("add", "large-0", 10, ("large-1", "small-0", "small-1"),
                        steps[1].available_after), steps[2])
        self.assertEqual(self.executor.execute(replace(self.rec, transition=swapped), self.observe).status, "rejected")
        invalid = replace(steps[0], impact_s=float("nan"))
        self.assertEqual(self.executor.execute(replace(self.rec, transition=(invalid, *steps[1:])), self.observe).status, "rejected")
        self.assertEqual(self.executor.execute(self.rec, lambda: replace(self.evidence(), memory_at=self.now - 31)).status, "rejected")

    def test_membership_divergence_reports_actual_state(self):
        def diverged():
            s = self.evidence()
            if self.executor.phase.get("large-0") == "starting":
                return replace(s, workers=frozenset({"large-1"}))
            return s
        result = self.executor.execute(self.rec, diverged)
        self.assertEqual((result.status, result.workers), ("degraded", frozenset({"large-1"})))

    def test_startup_checks_resource_changes_and_deadline(self):
        def overloaded():
            s = self.evidence()
            if self.executor.phase.get("large-0") == "starting":
                self.pending.clear()
                return replace(s, memory={**s.memory, "large-0": .8})
            return s
        result = self.executor.execute(self.rec, overloaded)
        self.assertEqual((result.status, result.workers), ("rolled_back", frozenset({"small-0", "large-1"})))
        self.executor = PlacementExecutor(self.configs, clock=lambda: self.now)
        def late():
            if self.executor.phase.get("large-0") == "starting":
                self.now = 32
            s = self.evidence()
            if self.executor.phase.get("large-0") == "starting":
                self.pending.clear()
            return s
        self.assertEqual(self.executor.execute(self.rec, late).status, "rolled_back")
        self.assertIn("placement_timeout", [e["event"] for e in self.executor.events])

    def test_interrupted_phase_keeps_its_deadline(self):
        self.executor.startup_timeout_s = .1
        def interrupted():
            if self.executor.phase.get("large-0") == "starting":
                raise KeyboardInterrupt()
            return self.evidence()
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, interrupted)
        self.now += 1
        self.assertEqual(self.executor.execute(self.rec, self.observe).status, "degraded")
        self.assertIn("placement_timeout", [e["event"] for e in self.executor.events])

    def test_failed_reverse_drain_preserves_membership(self):
        self.executor.drain_timeout_s = .03
        def busy():
            s = self.evidence()
            self.now += .02
            evidence = dict(s.evidence)
            for worker in ("large-1", "small-1"):
                if self.executor.phase.get(worker) == "draining":
                    evidence[worker] = replace(evidence[worker], inflight=1)
            return replace(s, evidence=evidence)
        result = self.executor.execute(self.rec, busy)
        self.assertEqual(result.status, "degraded")
        self.assertIn("small-1", result.workers)
        self.assertIn("small-1", result.failed_compensation)

    def test_malformed_inputs_reject_without_poisoning_state(self):
        for rec in (replace(self.rec, history=object()), replace(self.rec, profile={"bad": object()}),
                    replace(self.rec, current=["A"]), replace(self.rec, candidate=["B"]),
                    replace(self.rec, transition=(replace(self.rec.transition[0], available_after=["bad"]),))):
            self.assertEqual(self.executor.execute(rec, self.observe).status, "rejected")
        for changed in (lambda s: replace(s, memory=None),
                        lambda s: replace(s, evidence={**s.evidence, "small-0": None}),
                        lambda s: replace(s, workers=None),
                        lambda s: replace(s, placement=["A"])):
            self.assertEqual(self.executor.execute(self.rec, lambda: changed(self.evidence())).status, "rejected")
        self.assertEqual(self.executor.journal, {})

    def test_invalid_initial_membership_does_not_poison_later_execution(self):
        wrong = lambda: replace(self.evidence(), workers=frozenset({"large-0", "small-0"}))
        self.assertEqual(self.executor.execute(self.rec, wrong).status, "rejected")
        self.assertNotIn("A", self.executor.members)
        self.assertEqual(self.executor.execute(self.rec, self.observe).status, "succeeded")

    def test_observer_readiness_is_independent_of_phase(self):
        self.executor.startup_timeout_s = .01
        def not_ready():
            s = self.evidence()
            if self.executor.phase.get("large-0") == "starting":
                self.pending.clear()
                ev = s.evidence["large-0"]
                s = replace(s, evidence={**s.evidence, "large-0": replace(ev, ready=False)})
                self.now += .02
            return s
        result = self.executor.execute(self.rec, not_ready)
        self.assertNotEqual(result.status, "succeeded")
        self.assertEqual(self.runtime_members, {"large-1", "small-0"})

    def test_interrupted_compensation_resumes_remaining_reverse_steps(self):
        self.executor.drain_timeout_s = .3
        interrupted = False
        def observer():
            nonlocal interrupted
            s = self.evidence()
            if "small-1" not in self.runtime_members and self.executor.phase.get("small-1") == "stopping" and not interrupted:
                interrupted = True
                raise KeyboardInterrupt()
            if self.executor.phase.get("large-1") == "draining":
                self.now += .2
                ev = s.evidence["large-1"]
                return replace(s, evidence={**s.evidence, "large-1": replace(ev, inflight=1)})
            return s
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, observer)
        result = self.executor.execute(self.rec, observer)
        self.assertEqual((result.status, result.workers), ("rolled_back", frozenset({"large-1", "small-0"})))
        self.assertEqual(self.runtime_members, {"large-1", "small-0"})

    def test_blocking_observer_is_bounded_by_startup_deadline(self):
        self.executor.startup_timeout_s = .03
        release = Event()
        def blocked():
            if self.executor.phase.get("large-0") == "starting":
                release.wait(1)
            return self.evidence()
        start = monotonic()
        try:
            result = self.executor.execute(self.rec, blocked)
        finally:
            release.set()
        self.assertLess(monotonic() - start, .5)
        self.assertEqual((result.status, result.workers), ("degraded", frozenset({"large-1", "small-0"})))

    def test_terminal_success_requires_runtime_activation(self):
        class NoActivation(SimulatedObserver):
            def activate(self, name):
                pass
        result = self.executor.execute(self.rec, NoActivation(self))
        self.assertNotEqual(result.status, "succeeded")
        self.assertEqual(result.placement, "A")
        self.assertEqual(self.runtime_placement, "A")

    def test_interrupted_removal_reconciles_before_journal_update(self):
        class Interrupted(SimulatedObserver):
            done = False
            def __call__(self):
                snapshot = super().__call__()
                if (not self.done and self.case.executor.phase.get("large-1") == "stopping"
                        and "large-1" not in self.case.runtime_members):
                    self.done = True
                    raise KeyboardInterrupt()
                return snapshot
        observer = Interrupted(self)
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, observer)
        result = self.executor.execute(self.rec, observer)
        self.assertEqual((result.status, result.placement), ("succeeded", "B"))
        self.assertEqual(self.runtime_members, {"large-0", "small-0", "small-1"})

    def test_active_retry_observation_respects_original_deadline(self):
        self.executor.startup_timeout_s = .03
        class Interrupted(SimulatedObserver):
            done = False
            def __call__(self):
                if self.case.executor.phase.get("large-0") == "starting" and not self.done:
                    self.done = True
                    raise KeyboardInterrupt()
                return super().__call__()
        observer = Interrupted(self)
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, observer)
        release = Event()
        class Blocked(SimulatedObserver):
            def __call__(self):
                release.wait(1)
                return super().__call__()
        start = monotonic()
        try:
            result = self.executor.execute(self.rec, Blocked(self))
        finally:
            release.set()
        self.assertLess(monotonic() - start, .5)
        self.assertEqual(result.status, "degraded")

    def test_active_preflight_failure_is_not_ordinary_rejection(self):
        class Interrupted(SimulatedObserver):
            done = False
            def __call__(self):
                snapshot = super().__call__()
                if "large-0" in self.case.runtime_members and not self.done:
                    self.done = True
                    raise KeyboardInterrupt()
                return snapshot
        observer = Interrupted(self)
        with self.assertRaises(KeyboardInterrupt):
            self.executor.execute(self.rec, observer)
        def changed():
            state = self.evidence()
            ev = state.evidence["small-0"]
            return replace(state, evidence={**state.evidence, "small-0": replace(ev, ready=False)})
        result = self.executor.execute(self.rec, changed)
        self.assertEqual(result.status, "degraded")
        self.assertIn("large-0", result.workers)

    def test_completed_transition_transfers_state(self):
        self.assertEqual(self.executor.execute(self.rec, self.observe).status, "succeeded")
        self.assertEqual(self.runtime_placement, "B")
        reverse = Recommendation(1, 1, "B", "A", "recommend", "test", {}, {}, None, {},
                                 {"memory_reserve": .2, "transition_step_s": 10},
                                 (Step("add", "large-1", 10, ("large-0", "small-0", "small-1"),
                                       ("large-0", "large-1", "small-0", "small-1")),
                                  Step("remove", "large-0", 10, ("large-0", "large-1", "small-0", "small-1"),
                                       ("large-1", "small-0", "small-1")),
                                  Step("remove", "small-1", 10, ("large-1", "small-0", "small-1"),
                                       ("large-1", "small-0"))), 0, History())
        self.assertEqual(self.executor.execute(reverse, self.observe).status, "succeeded")
        self.assertEqual(self.runtime_placement, "A")
        self.assertEqual(self.runtime_members, {"large-1", "small-0"})
        self.assertEqual(self.executor.execute(self.rec, self.observe).status, "rejected")


if __name__ == "__main__":
    unittest.main()
