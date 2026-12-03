"""Exercise the hardware test client paths locally so skipped tests cannot hide harness errors."""

import json
import importlib.util
import unittest
from pathlib import Path

import httpx

spec = importlib.util.spec_from_file_location(
    "hardware_checks", Path(__file__).with_name("test_multi_gpu_integration.py"))
hardware = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hardware)


class IntegrationHarnessTests(unittest.TestCase):
    def test_all_hardware_client_checks_execute_with_controlled_http_responses(self):
        requests = []

        def respond(request):
            if request.url.path == "/ready":
                return httpx.Response(200, json={"status": "ready"})
            body = json.loads(request.content)
            requests.append(body)
            if body.get("stream"):
                payload = json.dumps({"model": body["model"], "choices": [
                    {"delta": {"content": "Hello"}}]})
                return httpx.Response(200, text=f"data: {payload}\n\ndata: [DONE]\n\n",
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"model": body["model"], "choices": [
                {"message": {"content": "Hello"}}]})

        class ControlledChecks(hardware.TwoGpuIntegrationTests):
            __unittest_skip__ = False

            async def asyncSetUp(self):
                self.client = httpx.AsyncClient(
                    base_url="http://controlled.invalid", transport=httpx.MockTransport(respond))
                self.addAsyncCleanup(self.client.aclose)

        result = unittest.TestResult()
        unittest.defaultTestLoader.loadTestsFromTestCase(ControlledChecks).run(result)
        self.assertEqual(result.testsRun, 4)
        self.assertFalse(result.skipped)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.failures, [])
        self.assertEqual({row["model"] for row in requests if row.get("stream")},
                         {hardware.LOW_MODEL, hardware.HIGH_MODEL})
