"""Replay existing HTTP and admission regressions through the installed wheel."""

import os
import unittest
from unittest.mock import patch

import test_multi_worker_gateway as gateway_tests
import test_worker_manager as manager_tests

try:
    from inference_routing import select
except ImportError:
    select = None


@unittest.skipIf(select is None, "optional extension absent")
class NativeGatewayTests(gateway_tests.MultiWorkerGatewayTests):
    async def asyncSetUp(self):
        environment = patch.dict(os.environ, {"ROUTING_BACKEND": "rust"})
        environment.start()
        self.addCleanup(environment.stop)
        await super().asyncSetUp()
        self.assertEqual(self.app.state.routing_backend, "rust")
        self.assertIs(self.app.state.manager.selector, select)


@unittest.skipIf(select is None, "optional extension absent")
class NativeManagerTests(manager_tests.WorkerManagerTests):
    def setUp(self):
        super().setUp()
        original = manager_tests.MultiWorkerManager

        def manager(*args, **kwargs):
            return original(*args, **kwargs, selector=select)

        factory = patch.object(manager_tests, "MultiWorkerManager", manager)
        factory.start()
        self.addCleanup(factory.stop)
