import asyncio
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from src.serving_config import load_config
from src.vllm_engine import ENGINE_VERSION, LOW_MODEL, VLLMEngine

ROOT = Path(__file__).resolve().parents[1]


class WorkerLaunchTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_token_is_passed_in_the_child_environment_not_argv(self):
        worker = load_config(ROOT / "configs/serving-a.json").workers[0]
        secret = "worker-service-secret"
        spawned = {}

        class FakeProcess:
            pid = 4321
            returncode = 0

            def poll(self):
                return None

        def fake_popen(command, **kwargs):
            spawned["command"] = command
            spawned["env"] = kwargs["env"]
            return FakeProcess()

        class ReadyUpstream:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get(self, url, headers=None):
                request = httpx.Request("GET", url)
                if url.endswith("/health"):
                    return httpx.Response(200, request=request)
                return httpx.Response(200, json={"data": [{"id": worker.model}]}, request=request)

        sibling_name, custom_name = "SIBLING_SERVICE_SECRET", "CUSTOM_WORKER_SECRET"
        engine = VLLMEngine(worker=worker, credential_env_names=(
            worker.service_token_env, sibling_name, custom_name))
        with patch.dict(os.environ, {worker.service_token_env: secret,
                                     sibling_name: "sibling-secret",
                                     custom_name: "custom-secret",
                                     "INFERENCE_API_TOKEN": "gateway-secret"}), \
                patch("src.vllm_engine.subprocess.Popen", fake_popen), \
                patch("src.vllm_engine.version", return_value=ENGINE_VERSION), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("httpx.AsyncClient", ReadyUpstream):
            await engine.start(worker.model)

        self.assertNotIn(secret, " ".join(spawned["command"]))
        self.assertNotIn(secret, json.dumps(engine.metadata))
        self.assertEqual(spawned["env"]["VLLM_API_KEY"], secret)
        for name in (worker.service_token_env, sibling_name, custom_name, "INFERENCE_API_TOKEN"):
            self.assertNotIn(name, spawned["env"])
        self.assertEqual(engine.metadata["launch_command"], spawned["command"])

    async def test_standalone_engine_keeps_its_existing_environment(self):
        spawned = {}
        class FakeProcess:
            pid = 4320
            returncode = 0
            def poll(self): return None
        def fake_popen(command, **kwargs):
            spawned.update(kwargs)
            return FakeProcess()
        class ReadyUpstream:
            def __init__(self, **kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *exc): return False
            async def get(self, url, headers=None):
                request = httpx.Request("GET", url)
                return (httpx.Response(200, request=request) if url.endswith("/health")
                        else httpx.Response(200, json={"data": [{"id": LOW_MODEL}]}, request=request))
        with patch.dict(os.environ, {"INFERENCE_API_TOKEN": "legacy-gateway-token"}), \
             patch("src.vllm_engine.subprocess.Popen", fake_popen), \
             patch("src.vllm_engine.stop_process_group", return_value={
                 "stopped": True, "forced": False, "error": None}), \
             patch("src.vllm_engine.version", return_value=ENGINE_VERSION), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_name", return_value="GPU"), \
             patch("httpx.AsyncClient", ReadyUpstream):
            engine = VLLMEngine()
            await engine.start(LOW_MODEL)
            self.assertEqual(spawned["env"]["INFERENCE_API_TOKEN"], "legacy-gateway-token")
            await engine.stop()

    async def test_modal_worker_logs_are_redacted_and_bounded_in_memory(self):
        worker = load_config(ROOT / "configs/serving-a.json").workers[0]
        spawned = {}

        class FakeProcess:
            pid = 4322
            returncode = 0
            stdout = io.BytesIO(
                b"loading model\nAuthorization: Bearer abcdef123456\nAPI_TOKEN=secret-value\n"
                + b"oversized=" + b"x" * 17000 + b"\n"
                + b"startup continues\n")

            def poll(self):
                return None

        def fake_popen(command, **kwargs):
            spawned.update(kwargs)
            spawned["command"] = command
            return FakeProcess()

        class ReadyUpstream:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get(self, url, headers=None):
                request = httpx.Request("GET", url)
                if url.endswith("/health"):
                    return httpx.Response(200, request=request)
                return httpx.Response(200, json={"data": [{"id": worker.model}]}, request=request)

        with patch.dict(os.environ, {"INFERENCE_WORKER_STARTUP_LOGS": "1",
                                       "INFERENCE_GPU_EVIDENCE_ROOT": "/tmp/validation-evidence",
                                       "INFERENCE_GPU_EVIDENCE_NONCE": "launch-123",
                                       worker.service_token_env: "worker-service-secret"}), \
                patch("src.vllm_engine.subprocess.Popen", fake_popen), \
                patch("src.vllm_engine.stop_process_group", return_value={
                    "stopped": True, "forced": False, "error": None}), \
                patch("src.vllm_engine.version", return_value=ENGINE_VERSION), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("httpx.AsyncClient", ReadyUpstream):
            engine = VLLMEngine(worker=worker)
            await engine.start(worker.model)
            self.assertIn("--worker-extension-cls", spawned["command"])
            self.assertEqual(spawned["env"]["INFERENCE_GPU_EXPECTED_UUID"], worker.gpu_uuid)
            self.assertEqual(spawned["env"]["INFERENCE_GPU_WORKER_ID"], worker.id)
            self.assertEqual(spawned["env"]["INFERENCE_GPU_EVIDENCE_NONCE"], "launch-123")
            self.assertIs(spawned["stdout"], subprocess.PIPE)
            self.assertIs(spawned["stderr"], subprocess.STDOUT)
            await asyncio.to_thread(engine._log_thread.join, 2)
            log = engine.startup_log()
            self.assertIn("loading model", log)
            self.assertIn("startup continues", log)
            self.assertNotIn("abcdef123456", log)
            self.assertNotIn("secret-value", log)
            self.assertNotIn("oversized", log)
            self.assertLessEqual(len(log.encode()), 16_384)
            await engine.stop()


if __name__ == "__main__":
    unittest.main()
