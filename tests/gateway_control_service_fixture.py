"""Subprocess fixture running the real Python lifecycle and Unix-socket service."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from src.gateway_control import ControlServer
from src.model_router import RoutingRequest
from src.serving_config import load_config
from src.worker_manager import MultiWorkerManager


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "tests/gateway_control_worker.py"


class ProcessEngine:
    def __init__(self, definition):
        self.definition = definition
        self.base_url = definition.endpoint
        self.model = None
        self.process = None
        self.on_spawn = None

    def is_alive(self):
        return self.process is not None and self.process.poll() is None

    async def start(self, model):
        self.model = model
        port = self.definition.endpoint.rsplit(":", 1)[1]
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(WORKER),
                port,
                model,
                self.definition.service_token_env,
            ],
            env=os.environ.copy(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        if self.on_spawn is not None:
            self.on_spawn(self.process)
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("HTTP worker exited during startup")
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", int(port))
                writer.close()
                await writer.wait_closed()
                return
            except OSError:
                await asyncio.sleep(0.02)
        raise RuntimeError("HTTP worker failed to start")

    async def prepare(self, model, messages, max_tokens):
        if os.environ.get("GATEWAY_COMPARISON_INJECT_FAILURE") == "1" and any(
            message.get("content") == "FAIL_FOR_BENCHMARK" for message in messages
        ):
            raise ValueError("controlled comparison preparation failure")
        RoutingRequest.model_validate(
            {"model": model, "messages": messages, "max_tokens": max_tokens}
        )
        if model != self.definition.model:
            raise ValueError("invalid test preparation")
        if os.environ.get("GATEWAY_CONTROL_SLOW_OPERATIONS"):
            await asyncio.sleep(6)
        return {
            "prompt_tokens": 1,
            "prompt_token_ids": [11],
            "eos_token_ids": [7],
            "formatted_prompt_sha256": "a" * 64,
            "chat_template_sha256": "b" * 64,
        }

    async def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                await asyncio.to_thread(self.process.wait, 3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                await asyncio.to_thread(self.process.wait)
        if os.environ.get("GATEWAY_CONTROL_SLOW_OPERATIONS"):
            await asyncio.sleep(6)
        self.model = None


class AcceptanceControlServer(ControlServer):
    async def _dispatch(self, name, args, lease, session):
        result = await super()._dispatch(name, args, lease, session)
        if name == "complete" and os.environ.get("GATEWAY_CONTROL_DELAY_COMPLETE"):
            marker = (
                Path(os.environ["GATEWAY_CONTROL_STREAM_HOLD"]) / "complete-ack-pending"
            )
            marker.touch()
            await asyncio.sleep(
                3 if os.environ.get("GATEWAY_CONTROL_LATE_COMPLETE") else 1
            )
        if name == "authorize_dispatch":
            marker = os.environ.get("GATEWAY_CONTROL_ORDER_MARKER")
            if marker:
                with open(marker, "a", encoding="utf-8") as evidence:
                    evidence.write(
                        json.dumps({"event": "authorized", "request": args["request"]})
                        + "\n"
                    )
            if os.environ.get("GATEWAY_CONTROL_REVOKE_AFTER_AUTHORIZE"):
                worker = args["worker"]
                self.manager.lifecycle.quarantined.add(worker)
                self.manager.lifecycle.publish_control_state(worker)
        return result


async def main(config_path, socket_path):
    config_bytes = Path(config_path).read_bytes()
    config = load_config(config_path)
    manager = MultiWorkerManager(config, engine_factory=ProcessEngine)
    if not await manager.start():
        errors = {key: worker.startup_error for key, worker in manager.workers.items()}
        raise RuntimeError(f"test worker pool failed to start: {errors}")
    service = AcceptanceControlServer(manager, socket_path, config_bytes)
    await service.start()
    Path(socket_path + ".ready").touch()
    print(
        json.dumps(
            {
                "ready": True,
                "workers": list(manager.workers),
                "worker_groups": {
                    key: worker.engine.process.pid
                    for key, worker in manager.workers.items()
                },
            }
        ),
        flush=True,
    )
    try:
        while True:
            command = await asyncio.to_thread(sys.stdin.readline)
            if not command:
                break
            command = command.strip()
            if command == "recover":
                generation = await manager.lifecycle.drain("small-0")
                print(
                    json.dumps(
                        {
                            "recovered_generation": generation,
                            "pins": len(manager.lifecycle.pins),
                            "quarantined": sorted(manager.lifecycle.quarantined),
                        }
                    ),
                    flush=True,
                )
            elif command == "stop":
                break
            else:
                raise RuntimeError("unknown fixture command")
    finally:
        await service.close()
        await manager.shutdown()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
