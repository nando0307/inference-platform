"""Actual loopback HTTP through Uvicorn, the gateway and CPU mock workers."""

import asyncio
import os
import socket
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import httpx
import uvicorn

from src.model_router import create_app
from src.serving_config import load_config
from src.vllm_engine import HIGH_MODEL, LOW_MODEL
from test_model_router import LocalUpstream
from test_multi_worker_gateway import FakeWorkerEngine, ROOT
from test_routing_backend import implementations


class SocketRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_models_and_streams_over_http_with_each_backend(self):
        upstream = LocalUpstream()
        endpoint = await upstream.start()
        self.addAsyncCleanup(upstream.close)
        config = load_config(ROOT / "configs/serving-b.json")
        config = replace(config, workers=tuple(replace(row, endpoint=endpoint) for row in config.workers))
        for backend, _ in implementations():
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as state, patch.dict(
                os.environ, {"ROUTING_BACKEND": backend, "XDG_STATE_HOME": state,
                             "INFERENCE_API_TOKEN": "socket-test",
                             **{row.service_token_env: "internal-test" for row in config.workers}},
            ):
                app = create_app(config=config, worker_engine_factory=FakeWorkerEngine)
                listener = socket.socket()
                listener.bind(("127.0.0.1", 0))
                listener.listen()
                listener.setblocking(False)
                port = listener.getsockname()[1]
                server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
                task = asyncio.create_task(server.serve(sockets=[listener]))
                try:
                    async with asyncio.timeout(10):
                        while not server.started:
                            if task.done():
                                await task
                                self.fail("gateway exited before startup")
                            await asyncio.sleep(0.01)
                    self.assertEqual(app.state.routing_backend, backend)
                    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                                 headers={"authorization": "Bearer socket-test"}) as client:
                        for model in (LOW_MODEL, HIGH_MODEL):
                            for stream in (False, True):
                                response = await client.post("/v1/chat/completions", json={
                                    "model": model, "messages": [{"role": "user", "content": "hello"}],
                                    "max_tokens": 1, "stream": stream,
                                })
                                self.assertEqual(response.status_code, 200, response.text)
                                if stream:
                                    self.assertIn("data: [DONE]", response.text)
                                    self.assertIn(model, response.text)
                                else:
                                    self.assertEqual(response.json()["model"], model)
                                self.assertEqual(upstream.requests[-1]["model"], model)
                finally:
                    server.should_exit = True
                    await asyncio.wait_for(task, 10)
                    listener.close()
