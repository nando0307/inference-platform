"""Independent worked examples for the optional installed selector contract."""

import copy
import os
import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

from src.model_router import RouterError, create_app
from src.routing import Candidate, select
from src.serving_config import load_config
from src.worker_manager import MultiWorkerManager
from test_worker_manager import FakeEngine, ROOT, request


def implementations():
    yield "python", select
    try:
        from inference_routing import select as native
    except ImportError:
        if os.environ.get("ROUTING_BACKEND") == "rust":
            raise
    else:
        yield "rust", native


class SelectorContractTests(unittest.TestCase):
    def test_worked_examples_and_unchanged_inputs(self):
        # Expected values come from the documented policies, not the other backend.
        huge = 2 ** 130
        pairs = (Candidate("é", 1, 0, huge), Candidate("a", 0, 1, huge))
        cases = [
            (pairs, "least-inflight", None, {"gone": -huge}, ("a", {"gone": -huge})),
            (pairs, "least-queue-depth", None, {}, ("é", {})),
            (pairs, "round-robin", "a", {}, ("é", {})),
            (pairs, "round-robin", "😀", {}, ("a", {})),
            (pairs, "weighted-capacity", None, {"a": -huge, "é": huge},
             ("é", {"a": 0, "é": 0})),
            (pairs, "weighted-capacity", None, {}, ("a", {"a": -huge, "é": huge})),
            ((pairs[0],), "weighted-capacity", "a", {"a": huge, "é": -huge},
             ("é", {"é": -huge})),
        ]
        for name, selector in implementations():
            for candidates, policy, cursor, credits, expected in cases:
                with self.subTest(backend=name, policy=policy, cursor=cursor):
                    before = copy.deepcopy((candidates, credits))
                    self.assertEqual(selector(candidates, policy, cursor, credits), expected)
                    self.assertEqual((candidates, credits), before)
            tied = (Candidate("b", 0, 0, 1), Candidate("a", 0, 0, 3))
            for policy in ("least-inflight", "least-queue-depth", "round-robin", "weighted-capacity"):
                self.assertEqual(selector(tied, policy, None, {})[0], "a")
            credits = {}
            chosen = []
            for _ in range(8):
                worker, credits = selector(tied, "weighted-capacity", None, credits)
                chosen.append(worker)
            self.assertEqual(chosen, ["a", "a", "b", "a"] * 2)
            self.assertEqual(credits, {"a": 0, "b": 0})

    def test_native_invalid_arguments_raise_ordinary_exceptions(self):
        try:
            from inference_routing import select_tuples
        except ImportError:
            self.skipTest("optional extension absent")
        for rows, policy, cursor, credits in [
            ([], "round-robin", None, {}),
            ([("a", 0, 0, 1)], "bad", None, {}),
            ([("a", -1, 0, 1)], "round-robin", None, {}),
            ([("a", 0, 0, 0)], "round-robin", None, {}),
            ([("a", 0, 0, -1)], "round-robin", None, {}),
            ([("a", 0, 0, 1)] * 2, "round-robin", None, {}),
            ([("a", 0, 0, 1)], "round-robin", None, {"a": "bad"}),
        ]:
            with self.subTest(rows=rows, policy=policy):
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    select_tuples(rows, policy, cursor, credits)


class StartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_backend_and_missing_extension_at_actual_startup(self):
        for backend, error in [("bad", ValueError), ("rust", RuntimeError), ("python", None)]:
            with self.subTest(backend=backend), patch.dict(os.environ, {"ROUTING_BACKEND": backend}), \
                    patch.dict(sys.modules, {"inference_routing": None}):
                app = create_app(config=load_config(ROOT / "configs/serving-b.json"),
                                 worker_engine_factory=FakeEngine, mode="remote")
                if error:
                    with self.assertRaises(error):
                        async with app.router.lifespan_context(app):
                            self.fail("startup must fail")
                else:
                    async with app.router.lifespan_context(app):
                        self.assertEqual(app.state.routing_backend, "python")
                        self.assertIs(app.state.manager.selector, select)
                        with patch.dict(os.environ, {"ROUTING_BACKEND": "bad"}):
                            lease = app.state.manager.submit(request(), "immutable-backend")
                            await lease.ready
                            await app.state.manager.release(lease, True)

    async def test_pinning_failure_does_not_commit_and_dispatch_requires_authorization(self):
        import tempfile
        with tempfile.TemporaryDirectory() as state, patch.dict(os.environ, {"XDG_STATE_HOME": state}):
            for name, selector in implementations():
                config = replace(load_config(ROOT / "configs/serving-b.json"), policy="weighted-capacity")
                manager = MultiWorkerManager(config, engine_factory=FakeEngine, selector=selector)
                await manager.start()
                try:
                    with patch.object(manager.lifecycle, "pin", side_effect=RuntimeError("lost generation")):
                        with self.assertRaises(RouterError):
                            manager.submit(request(), "failed")
                    self.assertEqual(manager.routing_cursor, {})
                    self.assertEqual(manager.routing_credits, {})
                    self.assertTrue(all(not w.active and not w.queue for w in manager.workers.values()))
                    lease = manager.submit(request(), "accepted")
                    await lease.ready
                    with patch.object(manager.lifecycle, "authorize_dispatch", side_effect=RuntimeError("fenced")):
                        with self.assertRaises(RouterError):
                            manager.authorize_dispatch(lease)
                    await manager.release(lease, False)
                finally:
                    await manager.shutdown()

    async def test_ineligible_selection_reserves_nothing(self):
        manager = MultiWorkerManager(load_config(ROOT / "configs/serving-b.json"),
                                     engine_factory=FakeEngine, mode="remote",
                                     selector=lambda *args: ("not-eligible", {}))
        await manager.start()
        try:
            with self.assertRaises(RouterError):
                manager.submit(request(), "invalid")
            self.assertFalse(manager.routing_cursor)
            self.assertTrue(all(not w.active and not w.queue for w in manager.workers.values()))
        finally:
            await manager.shutdown()
