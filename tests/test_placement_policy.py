"""Oracles: the fixed D/B benchmark's ten-second hysteresis contract."""

import unittest

from benchmarks.placement_policy import Observation, QueuePolicy


def observation(at, placement="D", queued=1, active=2, healthy=True):
    members = frozenset({"small-0", "large-0"} | ({"small-1"} if placement == "B" else set()))
    return Observation(at, placement, members, healthy, active, queued,
                       tuple((key, 0) for key in sorted(members)))


class QueuePolicyTests(unittest.TestCase):
    def feed(self, policy, start, end, **kwargs):
        return [d for t in range(start, end + 1)
                if (d := policy.observe(observation(t, **kwargs))) is not None]

    def test_pressure_requires_three_complete_windows(self):
        policy = QueuePolicy()
        decisions = self.feed(policy, 0, 30)
        self.assertEqual([d.at for d in decisions if d.action == "transition"], [30])
        self.assertEqual(decisions[-1].target, "B")
        self.assertTrue(policy.pending)
        self.assertTrue(all(d.action == "hold" for d in self.feed(policy, 31, 60)))

    def test_six_low_windows_and_residence_from_commit(self):
        policy = QueuePolicy()
        self.feed(policy, 0, 30)
        policy.settled(40, succeeded=True)
        decisions = self.feed(policy, 41, 140, placement="B", queued=0, active=1)
        transitions = [d for d in decisions if d.action == "transition"]
        self.assertEqual([d.at for d in transitions], [130])
        self.assertEqual(transitions[0].target, "D")

    def test_missing_sample_resets_pressure(self):
        policy = QueuePolicy()
        self.feed(policy, 0, 19)
        self.feed(policy, 21, 40)
        self.assertFalse(policy.pending)
        self.assertEqual(self.feed(policy, 41, 60)[-1].target, "B")

    def test_unhealthy_boundary_sample_fences_completed_pressure_windows(self):
        policy = QueuePolicy()
        self.feed(policy, 0, 29)
        decision = policy.observe(observation(30, healthy=False))
        self.assertIsNone(decision)
        self.assertFalse(policy.pending)

    def test_unhealthy_observation_invalidates_window(self):
        policy = QueuePolicy()
        self.feed(policy, 0, 19)
        policy.observe(observation(20, healthy=False))
        self.assertFalse(any(d.action == "transition" for d in self.feed(policy, 21, 50)))

    def test_failure_disables_further_attempts(self):
        policy = QueuePolicy()
        self.feed(policy, 0, 30)
        policy.settled(40, succeeded=False)
        self.assertTrue(all(d.action == "hold" for d in self.feed(policy, 41, 100)))
        self.assertEqual(policy.attempts, 1)

    def test_late_pressure_cannot_start_operation(self):
        policy = QueuePolicy()
        decisions = self.feed(policy, 300, 340)
        self.assertEqual(next(d.reason for d in decisions if d.at == 330),
                         "insufficient_operation_budget")
        self.assertEqual(policy.attempts, 0)

    def test_non_monotonic_time_rejected(self):
        policy = QueuePolicy()
        policy.observe(observation(0))
        with self.assertRaises(ValueError):
            policy.observe(observation(0))

    def test_traffic_boundary_freezes_controller(self):
        policy = QueuePolicy()
        self.assertEqual(self.feed(policy, 690, 720)[-1].reason, "active_window_ended")

    def test_pressure_sample_threshold_is_inclusive(self):
        policy = QueuePolicy()
        decisions = []
        for at in range(31):
            decision = policy.observe(observation(at, queued=int(at % 10 < 5)))
            if decision:
                decisions.append(decision)
        self.assertEqual(decisions[-1].target, "B")
        below = QueuePolicy()
        for at in range(61):
            below.observe(observation(at, queued=int(at % 10 < 4)))
        self.assertEqual(below.attempts, 0)

    def test_attempt_limit_is_not_reset_by_success(self):
        policy = QueuePolicy()
        for at in range(720):
            placement = "B" if policy.attempts % 2 else "D"
            decision = policy.observe(observation(
                at, placement=placement, queued=int(placement == "D"),
                active=1 if placement == "B" else 2))
            if decision and decision.action == "transition":
                policy.settled(at + 10, succeeded=True)
        self.assertEqual(policy.attempts, 4)

    def test_unexpected_membership_cannot_trigger(self):
        from dataclasses import replace
        policy = QueuePolicy()
        for at in range(61):
            row = replace(observation(at), members=frozenset({"small-0"}))
            policy.observe(row)
        self.assertEqual(policy.attempts, 0)

class AdaptiveControllerSamplingTests(unittest.IsolatedAsyncioTestCase):
    async def test_sampler_continues_during_one_blocked_transition(self):
        import asyncio
        from benchmarks.adaptive_placement import AdaptiveController
        from benchmarks.placement_policy import Decision

        controller = AdaptiveController(object(), object(), object(), experiment_id="test",
                                        block=1, origin=asyncio.get_running_loop().time())
        entered, release = asyncio.Event(), asyncio.Event()
        observed = []
        operations = []
        original_observe = controller.policy.observe

        async def sample(elapsed):
            observed.append(elapsed)
            return observation(elapsed, queued=0)

        def decide(row):
            if len(observed) == 1:
                controller.policy.pending = True
                controller.policy.attempts = 1
                return Decision(row.at, "transition", "sustained_queue_pressure", "B")
            return original_observe(row)

        async def operation(decision):
            operations.append(decision.target)
            entered.set()
            await release.wait()
            controller.policy.settled(controller.clock() - controller.origin, succeeded=True)

        controller._observe = sample
        controller.policy.observe = decide
        controller._run_operation = operation
        controller.start()
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            await asyncio.sleep(1.2)
            self.assertGreaterEqual(len(observed), 2)
            self.assertEqual(operations, ["B"])
        finally:
            release.set()
            await controller.close()

    async def test_sampler_observes_at_origin_without_backfilling(self):
        import asyncio
        from benchmarks.adaptive_placement import AdaptiveController
        from benchmarks.placement_policy import Observation

        controller = AdaptiveController(object(), object(), object(), experiment_id="test",
                                        block=1, origin=asyncio.get_running_loop().time())
        first = asyncio.Event()
        observed = []

        async def sample(elapsed):
            observed.append(elapsed)
            first.set()
            return Observation(elapsed, "D", frozenset({"small-0", "large-0"}), True,
                               0, 0, (("large-0", 0), ("small-0", 0)))

        controller._observe = sample
        controller.start()
        await asyncio.wait_for(first.wait(), timeout=0.2)
        await controller.close()
        self.assertTrue(observed)
        self.assertLess(observed[0], 0.1)
