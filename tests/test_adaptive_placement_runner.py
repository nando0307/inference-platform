"""Real TCP CPU fixture acceptance for a static placement benchmark arm."""

import asyncio
import json
import os
import signal
import stat
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI

from benchmarks.adaptive_placement_runner import run_arm
from benchmarks.workload_generator.executor import replay_trace as real_replay_trace
from benchmarks.workload_generator.executor import _request as real_request
from src.serving_config import load_config
from src.vllm_engine import HIGH_MODEL, LOW_MODEL
from tests.test_live_placement_acceptance import CpuEngine, ROOT


class AdaptiveRunnerCpuAcceptanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_static_and_adaptive_arms_use_real_http_and_clean_workers(self):
        with tempfile.TemporaryDirectory(prefix="adaptive-placement-cpu-") as temporary:
            root = Path(temporary)
            os.chmod(root, 0o700)
            endpoints = {}
            for worker_id in ("small-0", "large-0", "small-1"):
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    endpoints[worker_id] = f"http://127.0.0.1:{listener.getsockname()[1]}"
            config_paths = {}
            for name in ("D", "B"):
                path = ROOT / f"configs/serving-{name.lower()}.json"
                raw = json.loads(path.read_text(encoding="utf-8"))
                for worker in raw["workers"]:
                    worker["endpoint"] = endpoints[worker["id"]]
                target = root / f"serving-{name.lower()}.json"
                target.write_text(json.dumps(raw), encoding="utf-8")
                config_paths[name] = target
            config = load_config(config_paths["D"])
            revisions = {model.id: model.revision for model in config.models.values()}

            CpuEngine.fixture_processes = {}
            CpuEngine.fixture_revisions = {LOW_MODEL: "cpu-small", HIGH_MODEL: "cpu-large"}
            CpuEngine.fixture_environments = {}
            CpuEngine.fixture_owned_processes = []
            token_files = {}
            for worker_id in endpoints:
                token_file = root / f"{worker_id}.token"
                token_files[worker_id] = token_file
                event_file = root / f"{worker_id}.jsonl"
                mode_file = root / f"{worker_id}.mode"
                mode_file.write_text("valid", encoding="utf-8")
                CpuEngine.fixture_environments[worker_id] = {
                    **os.environ,
                    "FIXTURE_WORKER_ID": worker_id,
                    "FIXTURE_MODEL": LOW_MODEL if worker_id.startswith("small") else HIGH_MODEL,
                    "FIXTURE_TOKEN_FILE": str(token_file),
                    "FIXTURE_EVENT_FILE": str(event_file),
                    "FIXTURE_MODE_FILE": str(mode_file),
                    "FIXTURE_PROBE_PENDING": str(root / "unused-pending"),
                    "FIXTURE_PROBE_RELEASE": str(root / "unused-release"),
                }
            def factory(definition):
                token_files[definition.id].write_text(os.environ[definition.service_token_env], encoding="utf-8")
                token_files[definition.id].chmod(0o600)
                return CpuEngine(definition)

            trace = root / "trace.jsonl"
            records = []
            for index, model in enumerate((LOW_MODEL, HIGH_MODEL)):
                records.append({
                    "trace_schema_version": 1, "trace_id": "cpu-trace", "request_id": f"cpu-{index}",
                    "scenario_id": "cpu-fixture", "phase_id": "low_before", "scheduled_offset_s": 0,
                    "model": model, "model_revision": revisions[model], "messages": [{"role": "user", "content": "hello"}],
                    "input_profile": "short", "target_prompt_tokens": None, "actual_prompt_tokens": None,
                    "output_profile": "short", "max_tokens": 8, "temperature": 0, "top_p": 1,
                    "stream": False, "request_timeout_s": 10, "cancel_after_s": None,
                })
            trace.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            meta = {"trace_schema_version": 1, "trace_id": "cpu-trace", "scenario_id": "cpu-fixture",
                    "duration_s": 0.5, "phases": [{"id": "low_before", "start_s": 0, "end_s": 0.5, "rate_rps": 20}],
                    "active_observation_end_s": 0.5, "request_count": 2,
                    "models": {model: {"revision": revision} for model, revision in revisions.items()}}
            trace.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
            output = root / "arm"
            try:
                with patch("src.live_placement_adapter.sys.platform", "linux"):
                    result = await run_arm(
                        trace_path=trace, config_d_path=config_paths["D"],
                        config_b_path=config_paths["B"], policy="static-d", block=1,
                        output=output, engine_factory=factory,
                        resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"},
                        max_inflight=4, max_connections=4)
                self.assertTrue(result["complete"])
                rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 2)
                self.assertEqual({row["status"] for row in rows}, {"success"})
                self.assertTrue(all(row.get("server_request_id") for row in rows))
                run_meta = json.loads((output / "results.run.json").read_text())
                self.assertTrue(run_meta["cleanup_proven"])
                self.assertEqual(run_meta["policy"], "static-d")

                class FailedController:
                    def __init__(self, *args, **kwargs):
                        self.failure = {"status": "rejected", "reason_code": "source_not_fresh"}
                        self.operations = [self.failure]
                        self.decisions = []
                        self.resource_samples = []
                        self.task = None

                    def start(self):
                        pass

                    async def close(self):
                        pass

                with patch("src.live_placement_adapter.sys.platform", "linux"), \
                     patch("benchmarks.adaptive_placement_runner.AdaptiveController", FailedController):
                    rejected = await run_arm(
                        trace_path=trace, config_d_path=config_paths["D"],
                        config_b_path=config_paths["B"], policy="adaptive", block=1,
                        output=root / "rejected", engine_factory=factory,
                        resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"},
                        max_inflight=4, max_connections=4)
                self.assertFalse(rejected["complete"])
                rejected_meta = json.loads((root / "rejected/results.run.json").read_text())
                self.assertTrue(rejected_meta["cleanup_proven"])
                self.assertEqual(rejected_meta["incomplete_reason"], "controller_operation_failed")

                warmup_calls = 0

                async def failed_warmup(*args, **kwargs):
                    nonlocal warmup_calls
                    row = await real_request(*args, **kwargs)
                    warmup_calls += 1
                    if warmup_calls == 6:
                        row["status"] = "error"
                        row["error_code"] = "fixture_failure"
                    return row

                with patch("src.live_placement_adapter.sys.platform", "linux"), \
                     patch("benchmarks.adaptive_placement_runner._request", failed_warmup):
                    with self.assertRaisesRegex(RuntimeError, "warmups failed"):
                        await run_arm(
                            trace_path=trace, config_d_path=config_paths["D"],
                            config_b_path=config_paths["B"], policy="static-d", block=1,
                            output=root / "failed-warmup", engine_factory=factory,
                            resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"})
                failed_meta = json.loads((root / "failed-warmup/results.run.json").read_text())
                evidence_path = root / "failed-warmup/warmups.jsonl"
                evidence = [json.loads(line) for line in evidence_path.read_text().splitlines()]
                self.assertEqual(len(evidence), 6)
                self.assertEqual(failed_meta["warmups"], evidence)
                self.assertEqual(evidence[-1]["status"], "error")
                self.assertEqual(evidence[-1]["error_code"], "fixture_failure")
                self.assertTrue(evidence[-1]["server_request_id"])
                self.assertNotIn("Reply with ready", evidence_path.read_text())
                self.assertEqual(stat.S_IMODE(evidence_path.stat().st_mode), 0o600)

                records[1]["scheduled_offset_s"] = 3
                trace.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
                meta["duration_s"] = 5
                trace.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

                class UnsafeController:
                    def __init__(self, *args, **kwargs):
                        self.stop = asyncio.Event()
                        self.failure = None
                        self.task = None
                        self.operations = []
                        self.decisions = []
                        self.resource_samples = []

                    def start(self):
                        async def fail():
                            await asyncio.sleep(.05)
                            self.failure = {"reason_code": "source_not_fresh"}
                            self.stop.set()
                        self.task = asyncio.create_task(fail())

                    async def close(self):
                        await self.task

                started = asyncio.get_running_loop().time()
                with patch("src.live_placement_adapter.sys.platform", "linux"), \
                     patch("benchmarks.adaptive_placement_runner.AdaptiveController", UnsafeController):
                    with self.assertRaisesRegex(RuntimeError, "safety is unproven"):
                        await run_arm(
                            trace_path=trace, config_d_path=config_paths["D"],
                            config_b_path=config_paths["B"], policy="adaptive", block=1,
                            output=root / "unsafe", engine_factory=factory,
                            resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"},
                            max_inflight=4, max_connections=4)
                self.assertLess(asyncio.get_running_loop().time() - started, 3)
                unsafe = json.loads((root / "unsafe/results.run.json").read_text())
                self.assertFalse(unsafe["complete"])
                self.assertTrue(unsafe["cleanup_proven"])
                self.assertEqual(unsafe["incomplete_reason"], "controller_safety_unproven")
                self.assertNotIn("cpu-1", [row["request_id"] for row in
                                  (json.loads(line) for line in (root / "unsafe/results.jsonl").read_text().splitlines())])
                real_is_alive = CpuEngine.is_alive
                unhealthy = {"small-1": False}

                def health(worker):
                    return real_is_alive(worker) and not (
                        worker.definition.id == "small-1" and unhealthy["small-1"])

                with patch.object(CpuEngine, "is_alive", health), \
                     patch("src.live_placement_adapter.sys.platform", "linux"):
                    unhealthy["small-1"] = True
                    with self.assertRaises(RuntimeError):
                        await run_arm(
                            trace_path=trace, config_d_path=config_paths["D"],
                            config_b_path=config_paths["B"], policy="static-b", block=1,
                            output=root / "startup-degraded", engine_factory=factory,
                            resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"})
                    startup_degraded = json.loads((root / "startup-degraded/results.run.json").read_text())
                    self.assertFalse(startup_degraded["complete"])
                    self.assertEqual(startup_degraded["layout_health_failure"]["stage"], "startup")
                    self.assertTrue((root / "startup-degraded/events.json").exists())

                    unhealthy["small-1"] = False
                    warmup_count = 0

                    async def after_warmups(*args, **kwargs):
                        nonlocal warmup_count
                        result = await real_request(*args, **kwargs)
                        warmup_count += 1
                        if warmup_count == 6:
                            unhealthy["small-1"] = True
                        return result

                    with patch("benchmarks.adaptive_placement_runner._request", after_warmups):
                        with self.assertRaisesRegex(RuntimeError, "Post-warmup"):
                            await run_arm(
                                trace_path=trace, config_d_path=config_paths["D"],
                                config_b_path=config_paths["B"], policy="static-b", block=1,
                                output=root / "warmup-degraded", engine_factory=factory,
                                resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"})
                    warmup_degraded = json.loads((root / "warmup-degraded/results.run.json").read_text())
                    self.assertIn(warmup_degraded["layout_health_failure"]["stage"],
                                  {"post_warmup", "warmup_event"})
                    self.assertFalse(warmup_degraded["complete"])

                    unhealthy["small-1"] = False

                    async def fail_during_replay(records, endpoint, **kwargs):
                        on_result = kwargs["on_result"]

                        def observe_result(row):
                            on_result(row)
                            if row["request_id"] == "cpu-0":
                                unhealthy["small-1"] = True

                        kwargs["on_result"] = observe_result
                        return await real_replay_trace(records, endpoint, **kwargs)

                    with patch("benchmarks.adaptive_placement_runner.replay_trace", fail_during_replay):
                        with self.assertRaisesRegex(RuntimeError, "safety is unproven"):
                            await run_arm(
                                trace_path=trace, config_d_path=config_paths["D"],
                                config_b_path=config_paths["B"], policy="static-b", block=1,
                                output=root / "replay-degraded", engine_factory=factory,
                                resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"},
                                max_inflight=4, max_connections=4)
                    replay_degraded = json.loads((root / "replay-degraded/results.run.json").read_text())
                    self.assertEqual(replay_degraded["incomplete_reason"], "layout_health_unproven")
                    self.assertFalse(replay_degraded["complete"])
                    self.assertTrue(replay_degraded["layout_health_failure"])
                    replay_rows = [json.loads(line) for line in
                                   (root / "replay-degraded/results.jsonl").read_text().splitlines()]
                    self.assertNotIn("cpu-1", [row["request_id"] for row in replay_rows])

                failed_app = FastAPI()
                def fail_startup():
                    raise RuntimeError("fixture_startup_failed")
                failed_app.router.on_startup.append(fail_startup)
                with patch("benchmarks.adaptive_placement_runner.create_app", return_value=failed_app):
                    with self.assertRaises(RuntimeError):
                        await run_arm(
                            trace_path=trace, config_d_path=config_paths["D"],
                            config_b_path=config_paths["B"], policy="static-d", block=1,
                            output=root / "startup-failed", engine_factory=factory,
                            resource_probe=lambda _uuid: {"name": "Tesla T4", "telemetry": "available"})
                startup_meta = json.loads((root / "startup-failed/results.run.json").read_text())
                self.assertFalse(startup_meta["cleanup_proven"])
                self.assertIsNone(startup_meta["cleanup"]["worker_states"])
                self.assertTrue((root / "startup-failed/events.json").exists())

                # Drive the actual adaptive controller through the runner and its
                # loopback HTTP gateway. Five small-model offers per second keep
                # the CPU worker queue pressured; the independent oracle is the
                # documented three complete ten-second windows before scale-up.
                Path(CpuEngine.fixture_environments["small-0"]["FIXTURE_MODE_FILE"]).write_text(
                    "slow", encoding="utf-8")
                pressure_records = []
                for index in range(150):
                    row = dict(records[0])
                    row.update(request_id=f"pressure-{index}", phase_id="pressure",
                               scheduled_offset_s=index / 5)
                    pressure_records.append(row)
                trace.write_text("".join(json.dumps(row) + "\n" for row in pressure_records),
                                 encoding="utf-8")
                # Keep the gateway live through the documented quiet-window and
                # minimum-residence boundaries so scale-down is exercised by the
                # real runner, not only by QueuePolicy unit tests.
                meta.update(duration_s=140, active_observation_end_s=30, request_count=len(pressure_records),
                            phases=[{"id": "pressure", "start_s": 0, "end_s": 30, "rate_rps": 5}])
                trace.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
                adaptive_output = root / "adaptive-pressure"
                with patch("src.live_placement_adapter.sys.platform", "linux"):
                    adaptive_result = await run_arm(
                        trace_path=trace, config_d_path=config_paths["D"],
                        config_b_path=config_paths["B"], policy="adaptive", block=1,
                        output=adaptive_output, engine_factory=factory,
                        resource_probe=lambda _uuid: {
                            "name": "Tesla T4", "telemetry": "available",
                            "memory_total_bytes": 1_000_000_000,
                            "memory_used_bytes": 100_000_000,
                        },
                        runtime_evidence_verifier=lambda worker, generation:
                            CpuEngine(worker).runtime_evidence(worker, generation),
                        max_inflight=64, max_connections=64)
                adaptive_meta = json.loads((adaptive_output / "results.run.json").read_text())
                self.assertTrue(adaptive_result["adaptive_exercised"], {
                    "result": adaptive_result,
                    "decisions": adaptive_meta.get("controller_decisions"),
                    "operations": adaptive_meta.get("operations"),
                    "controller_failure": adaptive_meta.get("controller_failure"),
                })
                self.assertTrue(adaptive_result["complete"], adaptive_result)
                transitions = [decision for decision in adaptive_meta["controller_decisions"]
                               if decision["action"] == "transition"]
                self.assertEqual(len(transitions), 2, adaptive_meta["controller_decisions"])
                self.assertEqual(
                    [(row["at"], row["action"], row["reason"], row.get("target"))
                     for row in transitions],
                    [(30, "transition", "sustained_queue_pressure", "B"),
                     (130, "transition", "sustained_low_occupancy", "D")],
                )
                self.assertGreaterEqual(transitions[0]["at"], 30)
                operations = adaptive_meta["operations"]
                self.assertEqual(len(operations), 2)
                self.assertGreaterEqual(operations[0]["started_at_s"], 30)
                self.assertEqual((operations[0]["source"], operations[0]["target"],
                                  operations[0]["status"]), ("D", "B", "succeeded"))
                self.assertGreaterEqual(
                    operations[1]["started_at_s"],
                    operations[0]["committed_at_s"] + 90,
                )
                self.assertEqual((operations[1]["source"], operations[1]["target"],
                                  operations[1]["status"]), ("B", "D", "succeeded"))
                self.assertEqual(adaptive_meta["final_snapshot"]["placement"], "D")
                self.assertTrue(adaptive_meta["cleanup_proven"])

                for process in CpuEngine.fixture_owned_processes:
                    self.assertIsNotNone(process.poll())
                    with self.assertRaises(ProcessLookupError):
                        os.killpg(process.pid, 0)
            finally:
                for process in CpuEngine.fixture_owned_processes:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
