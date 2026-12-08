import asyncio
import builtins
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import pty
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch


def load_runner(block_cache=False):
    modal = types.ModuleType("modal")
    modal.interact = lambda: None
    modal.App = lambda name: types.SimpleNamespace(
        function=lambda **kwargs: lambda fn: fn,
        local_entrypoint=lambda: lambda fn: fn,
    )
    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def __getattr__(self, name):
            return lambda *args, **kwargs: self

    modal.Image = Image
    class Volume:
        def commit(self):
            return None
    modal.Volume = types.SimpleNamespace(from_name=lambda *args, **kwargs: Volume())
    saved = sys.modules.get("modal")
    sys.modules["modal"] = modal
    try:
        path = Path(__file__).parents[1] / "modal_two_gpu_validation.py"
        spec = importlib.util.spec_from_file_location("modal_two_gpu_validation_tests", path)
        module = importlib.util.module_from_spec(spec)
        original_import = builtins.__import__
        def import_without_cache(name, *args, **kwargs):
            if name == "modal_hf_cache":
                raise ModuleNotFoundError("No module named 'modal_hf_cache'")
            return original_import(name, *args, **kwargs)
        if block_cache:
            with patch("builtins.__import__", side_effect=import_without_cache):
                spec.loader.exec_module(module)
        else:
            spec.loader.exec_module(module)
        return module
    finally:
        if saved is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved


runner = load_runner()


def fake_volume(artifacts, on_write=None, on_enter=None):
    class Call:
        def __init__(self, sync_call, async_call):
            self.sync_call, self.aio = sync_call, async_call
        def __call__(self, *args, **kwargs):
            return self.sync_call(*args, **kwargs)

    class Batch:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        async def __aenter__(self):
            if on_enter:
                await on_enter()
            return self
        async def __aexit__(self, *args): return False
        def __init__(self):
            self.put_file = Call(self.put, self.put_async)
        def put(self, data, path):
            payload = data.read()
            artifacts[path] = payload
            if on_write:
                on_write(path, payload)
        async def put_async(self, data, path):
            self.put(data, path)

    def batch_upload(**kwargs): return Batch()
    async def batch_upload_async(**kwargs): return Batch()
    def read_file(path): return artifacts[path]
    async def read_file_async(path):
        yield artifacts[path]

    return types.SimpleNamespace(
        batch_upload=Call(batch_upload, batch_upload_async),
        read_file=Call(read_file, read_file_async))


class DeviceEvidenceTests(unittest.TestCase):
    def test_workload_builder_imports_from_runtime_package(self):
        from src.workload_spec import build_workload

        self.assertTrue(callable(build_workload))

    def test_runner_import_does_not_require_cache_helper(self):
        isolated_runner = load_runner(block_cache=True)
        self.assertTrue(callable(isolated_runner.interactive_stdin_probe))

    uuids = ["GPU-00000000-0000-0000-0000-000000000001",
             "GPU-00000000-0000-0000-0000-000000000002"]

    def devices(self):
        return [{"name": "Tesla T4", "uuid": value, "memory_total_bytes": 16}
                for value in self.uuids]

    def test_requires_two_distinct_t4_uuids(self):
        self.assertEqual(len(runner.validate_devices(self.devices())), 2)
        with self.assertRaisesRegex(ValueError, "two visible"):
            runner.validate_devices(self.devices()[:1])
        duplicate = self.devices()
        duplicate[1]["uuid"] = duplicate[0]["uuid"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            runner.validate_devices(duplicate)
        malformed = self.devices()
        malformed[1]["uuid"] = "GPU-placeholder"
        with self.assertRaisesRegex(ValueError, "verifiable"):
            runner.validate_devices(malformed)
        wrong_gpu = self.devices()
        wrong_gpu[1]["name"] = "A10"
        with self.assertRaisesRegex(ValueError, "not a T4"):
            runner.validate_devices(wrong_gpu)

    def test_all_four_templates_bind_workers_to_observed_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            for placement in "ABCD":
                output = Path(directory) / f"{placement}.json"
                config, digest = runner.render_config(
                    Path(__file__).parents[1] / f"configs/serving-{placement.lower()}.json",
                    output, self.devices())
                self.assertEqual(config.placement, placement)
                self.assertEqual(len(digest), 64)
                for worker in config.workers:
                    self.assertEqual(worker.gpu_uuid, self.uuids[worker.cuda_device])
                rendered = json.loads(output.read_text())
                self.assertEqual(rendered["hosts"]["local"]["gpu_uuids"], self.uuids)

    def test_worker_pid_group_must_use_only_configured_gpu_uuid(self):
        row = {"pid": 22, "gpu_uuid": self.uuids[0], "process_name": "python"}
        self.assertEqual(runner._verify_worker_gpu_assignment(
            "small-0", self.uuids[0], 11, [row], {22: 11}), [row])
        wrong = {**row, "gpu_uuid": self.uuids[1]}
        with self.assertRaisesRegex(RuntimeError, "configured UUID"):
            runner._verify_worker_gpu_assignment(
                "small-0", self.uuids[0], 11, [row, wrong], {22: 11})

    def test_renderer_rejects_malformed_device_data_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "config.json"
            with self.assertRaises(ValueError):
                runner.render_config(Path(__file__).parents[1] / "configs/serving-a.json",
                                     output, self.devices()[:1])
            self.assertFalse(output.exists())

    def test_cuda_uuid_mapping_uses_visible_uuid_order_when_torch_uuid_is_missing(self):
        first, second = self.uuids
        inventory = [{"index": 2, "uuid": first}, {"index": 5, "uuid": second}]
        mapped, source = runner._map_cuda_uuid_order(
            inventory, [None, None], f"{second},{first}")
        self.assertEqual(mapped, [second, first])
        self.assertEqual(source, "CUDA_VISIBLE_DEVICES_UUIDs")

    def test_cuda_uuid_mapping_translates_visible_indices_to_nvidia_uuids(self):
        first, second = self.uuids
        inventory = [{"index": 2, "uuid": first}, {"index": 5, "uuid": second}]
        mapped, source = runner._map_cuda_uuid_order(inventory, [None, None], "5,2")
        self.assertEqual(mapped, [second, first])
        self.assertEqual(source, "CUDA_VISIBLE_DEVICES_indices")

    def test_cuda_uuid_mapping_fails_closed_on_unknown_visibility(self):
        inventory = [{"index": 2, "uuid": self.uuids[0]},
                     {"index": 5, "uuid": self.uuids[1]}]
        with self.assertRaisesRegex(RuntimeError, "unsupported GPU identifier"):
            runner._map_cuda_uuid_order(inventory, [None, None], "device-a,device-b")

    def test_cuda_uuid_mapping_uses_inventory_order_when_visibility_is_unset(self):
        inventory = [{"index": 5, "uuid": self.uuids[1]},
                     {"index": 2, "uuid": self.uuids[0]}]
        mapped, source = runner._map_cuda_uuid_order(inventory, [None, None], None)
        self.assertEqual(mapped, self.uuids)
        self.assertEqual(source, "nvidia_smi_visible_order")

    def test_cuda_uuid_mapping_rejects_partial_torch_evidence_that_conflicts(self):
        inventory = [{"index": 2, "uuid": self.uuids[0]},
                     {"index": 5, "uuid": self.uuids[1]}]
        with self.assertRaisesRegex(RuntimeError, "Partial PyTorch GPU UUID evidence conflicts"):
            runner._map_cuda_uuid_order(inventory, [self.uuids[1], None], "2,5")

    def test_cuda_uuid_mapping_rejects_complete_torch_evidence_conflicting_with_visibility(self):
        first, second = self.uuids
        inventory = [{"index": 2, "uuid": first}, {"index": 5, "uuid": second}]
        for visible in (f"{second},{first}", "5,2"):
            with self.subTest(visible=visible):
                with self.assertRaisesRegex(RuntimeError, "conflicts with the selected mapping"):
                    runner._map_cuda_uuid_order(inventory, [first, second], visible)

    def test_cuda_uuid_mapping_rejects_duplicate_inventory_uuids(self):
        inventory = [{"index": 2, "uuid": self.uuids[0]},
                     {"index": 5, "uuid": self.uuids[0]}]
        with self.assertRaisesRegex(RuntimeError, "distinct nvidia-smi GPU UUIDs"):
            runner._map_cuda_uuid_order(inventory, [None, None], "2,5")

    def test_failure_logs_redact_worker_credentials(self):
        logs = ("startup failed token=abc123 --api-key private-key "
                "authorization: Bearer bearer-secret")
        sanitized = runner._sanitize_log(logs.encode()).decode()
        for secret in ("abc123", "private-key", "bearer-secret"):
            self.assertNotIn(secret, sanitized)
        self.assertIn("[REDACTED]", sanitized)


class GatewayPreflightTests(unittest.TestCase):
    def test_gateway_preflight_does_not_require_modal_distribution_metadata(self):
        modules = {}
        for name in ("fastapi", "httpx", "uvicorn", "pydantic"):
            module = types.ModuleType(name)
            module.__version__ = "test-version"
            modules[name] = module

        def package_version(name):
            if name != "vllm":
                raise AssertionError(f"unexpected distribution metadata lookup: {name}")
            return "0.33.0"

        with patch.dict(sys.modules, modules), \
             patch.object(importlib.metadata, "version", side_effect=package_version):
            result = runner._check_gateway_imports()
        self.assertEqual(result["vllm"], "0.33.0")
        self.assertNotIn("modal", result)


class DeadlineAndEvidenceTests(unittest.TestCase):
    def test_source_bundle_hash_tracks_runner_and_repository_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src/module.py").write_bytes(b"source")
            (root / "src/plugins/worker.py").parent.mkdir(parents=True)
            (root / "src/plugins/worker.py").write_bytes(b"nested source")
            (root / "modal_two_gpu_validation.py").write_bytes(b"runner")
            (root / "README.md").write_bytes(b"repository")
            (root / ".git").mkdir()
            (root / ".git/metadata").write_bytes(b"excluded")
            (root / ".venv").mkdir()
            (root / ".venv/cache").write_bytes(b"excluded")
            evidence = root / "two-gpu-validation-results/run/summary-v1.json"
            evidence.parent.mkdir(parents=True)
            evidence.write_bytes(b"private runtime metadata")
            first = runner.source_bundle_hash(root)
            evidence.write_bytes(b"changed private runtime metadata")
            self.assertEqual(first, runner.source_bundle_hash(root))
            self.assertEqual(first, "1624ce3bca1ad77ac154f4792bd482128c058fe1e37db3e5f116e2a6858e8781")
            copied = root.parent / "image-source"
            expected_files = {
                "README.md", "modal_two_gpu_validation.py", "src/module.py",
                "src/plugins/worker.py",
            }
            for relative in expected_files:
                destination = copied / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((root / relative).read_bytes())
            self.assertEqual(
                {path.relative_to(copied).as_posix() for path in copied.rglob("*") if path.is_file()},
                expected_files)
            self.assertEqual(first, runner.source_bundle_hash(copied))
            (root / "modal_two_gpu_validation.py").write_bytes(b"runner edited")
            second = runner.source_bundle_hash(root)
            (root / "README.md").write_bytes(b"repository edited")
            third = runner.source_bundle_hash(root)
            self.assertNotEqual(first, second)
            self.assertNotEqual(second, third)
            self.assertTrue(runner._ignore_source_path(root / ".git/metadata", root))
            self.assertTrue(runner._ignore_source_path(root / ".venv/cache", root))
            self.assertTrue(runner._ignore_source_path(evidence, root))

    def test_traffic_activity_uses_public_aggregate_request_counters(self):
        before = {"workers": {"small-0": {"in_flight": 0}},
                  "worker_requests": {"small-0": {"completed": 1, "failed": 0}}}
        after = {"workers": {"small-0": {"in_flight": 0}},
                 "worker_requests": {"small-0": {"completed": 2, "failed": 0}}}
        unchanged = {"workers": {"small-0": {"in_flight": 0}},
                     "worker_requests": {"small-0": {"completed": 1, "failed": 0}}}
        active = {"workers": {"small-0": {"in_flight": 1}},
                  "worker_requests": {"small-0": {"completed": 1, "failed": 0}}}
        self.assertEqual(runner._confirmed_active_workers(before, after), ["small-0"])
        self.assertEqual(runner._confirmed_active_workers(before, unchanged), [])
        self.assertEqual(runner._confirmed_active_workers(active, active), ["small-0"])

    def test_telemetry_requires_sample_with_live_worker_activity(self):
        sample = {"phase": "during_protocol", "traffic_evidence": {
                      "active_workers": {"small-0": 1}, "confirmed": True},
                  "nvidia_smi": "GPU-00000000-0000-0000-0000-000000000001, Tesla T4, 1, 16, 2, driver\\n"
                               "GPU-00000000-0000-0000-0000-000000000002, Tesla T4, 1, 16, 2, driver"}
        self.assertFalse(runner._telemetry_complete([sample]))
        sample["traffic_evidence"] = None
        self.assertFalse(runner._telemetry_complete([sample]))

    def test_worker_command_evidence_includes_descendants_and_redacts_secrets(self):
        rows = [{"pid": 10, "ppid": 1, "pgid": 10, "command": "python engine --revision pinned"},
                {"pid": 11, "ppid": 10, "pgid": 10, "command": "python worker --api-key secret"}]
        evidence = runner._worker_process_evidence("small-0", 10,
            "GPU-00000000-0000-0000-0000-000000000001", rows,
            [{"pid": 11, "gpu_uuid": "GPU-00000000-0000-0000-0000-000000000001"}])
        self.assertEqual([row["pid"] for row in evidence], [10, 11])
        self.assertEqual(evidence[1]["gpu_uuid"], evidence[1]["expected_gpu_uuid"])
        self.assertNotIn("secret", evidence[1]["command"])

    def test_required_telemetry_rejects_missing_phase_and_unknown_after_cleanup(self):
        sample = "\n".join(("GPU-00000000-0000-0000-0000-000000000001, Tesla T4, 1, 16, 2, driver",
                              "GPU-00000000-0000-0000-0000-000000000002, Tesla T4, 1, 16, 2, driver"))
        phases = ["before_load", "after_load_before_traffic", "during_protocol", "after_cleanup"]
        complete = [{"phase": phase, "nvidia_smi": sample} for phase in phases]
        complete[2]["traffic_evidence"] = {"active_workers": ["small-0"], "confirmed": True}
        self.assertTrue(runner._telemetry_complete(complete))
        self.assertFalse(runner._telemetry_complete(complete[:-2]))
        complete[-1] = {"phase": "after_cleanup", "status": "unknown", "nvidia_smi": sample}
        complete[2].pop("traffic_evidence")
        self.assertFalse(runner._telemetry_complete(complete))

    def test_calibration_acceptance_requires_both_post_sweep_observations(self):
        telemetry = "\n".join(
            f"GPU-00000000-0000-0000-0000-00000000000{n}, Tesla T4, 1, 16, 2, driver"
            for n in (1, 2))
        samples = [{"phase": phase, "nvidia_smi": telemetry} for phase in
                   ("before_load", "after_load_before_traffic", "after_cleanup")]
        for model in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-1.7B"):
            samples.append({"phase": "after_calibration", "nvidia_smi": telemetry,
                            "traffic_evidence": {"model": model, "confirmed": True}})
        self.assertTrue(runner._calibration_telemetry_complete({"gpu_samples": samples}))
        self.assertFalse(runner._telemetry_complete(samples))
        self.assertFalse(runner._calibration_telemetry_complete({"gpu_samples": samples[:-1]}))
        samples[-1]["status"] = "unknown"
        self.assertFalse(runner._calibration_telemetry_complete({"gpu_samples": samples}))

    def test_calibration_artifact_acceptance_requires_all_warmups_and_rate_samples(self):
        model = "Qwen/Qwen2.5-0.5B-Instruct"
        config = Path("configs/serving-d.json")
        from src.serving_config import load_config
        serving = load_config(config)
        spec = next(item for item in serving.models.values() if item.id == model)
        payload = {
            "schema_version": 2, "kind": "vllm_capacity_calibration", "complete": True,
            "client_limited": False,
            "target": {"model": model, "placement": "D", "model_revision": spec.revision,
                       "worker_ids": sorted(worker.id for worker in serving.workers if worker.model == model),
                       "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()},
            "workload": {"rates_rps": [0.1, 0.2, 0.4], "duration_seconds_per_rate": 30,
                         "max_tokens": 32, "max_inflight": 4, "max_pending": 8,
                         "request_timeout_seconds": 20, "slo_ms": 10_000,
                         "arrival_process": "constant_open_loop"},
            "warmups": [{"status": "success", "http_status": 200,
                          "response_id": f"chatcmpl-warm-{index}",
                          "finish_reason": "stop", "prompt_tokens": 1, "completion_tokens": 1}
                         for index in range(3)],
            "steps": [],
        }
        for rate, count in zip((0.1, 0.2, 0.4), (3, 6, 12)):
            payload["steps"].append({"complete": True, "offered_rate_rps": rate,
                "summary": {"scheduled": count, "submitted": count, "completed": count,
                            "failed": 0, "rejected": 0, "generator_dropped": 0, "incomplete": 0},
                "rows": [{"status": "success", "http_status": 200, "model": model,
                          "submitted": True, "offered": True,
                          "response_id": f"chatcmpl-request-{rate}-{index}", "prompt_tokens": 1,
                          "completion_tokens": 2, "total_tokens": 3,
                          "finish_reason": "stop"} for index in range(count)]})
        accepted = runner._assess_calibration_artifact(payload, model, config)
        self.assertTrue(accepted["complete"])
        self.assertTrue(accepted["valid"])
        self.assertEqual(accepted["completed_requests"], 21)

        payload["warmups"][0]["finish_reason"] = []
        self.assertIn("warmup_validation_failed",
                      runner._assess_calibration_artifact(payload, model, config)["reasons"])
        payload["warmups"][0]["finish_reason"] = "stop"
        payload["steps"][0]["rows"][0]["finish_reason"] = {}
        self.assertIn("rate_step_1_not_all_valid",
                      runner._assess_calibration_artifact(payload, model, config)["reasons"])
        payload["steps"][0]["rows"][0]["finish_reason"] = "stop"

        payload["steps"][1]["rows"][0]["status"] = "error"
        rejected = runner._assess_calibration_artifact(payload, model, config)
        self.assertTrue(rejected["complete"])
        self.assertFalse(rejected["valid"])

        payload["steps"][1]["rows"][0]["status"] = "success"
        payload["steps"][1]["rows"][0]["total_tokens"] = 999
        self.assertFalse(runner._assess_calibration_artifact(payload, model, config)["valid"])
        payload["steps"][1]["rows"][0]["total_tokens"] = 3
        payload["target"]["model_revision"] = "wrong-revision"
        self.assertFalse(runner._assess_calibration_artifact(payload, model, config)["valid"])

    def test_private_review_and_local_calibration_artifacts_are_excluded_from_modal_source(self):
        self.assertTrue(runner._ignore_source_path(Path(".lavish/review.html")))
        self.assertTrue(runner._ignore_source_path(Path("capacity-calibration-results/run.json")))

    def test_expired_local_finalization_preserves_incomplete_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            summary = {"run_id": "run-expired", "status": "completed"}
            with self.assertRaises(TimeoutError):
                runner._write_local_final_summary(summary, time.monotonic() - 1, path)
            self.assertEqual(json.loads(path.read_text())["status"], "incomplete")
            self.assertEqual(summary["status"], "incomplete")

    def test_failed_run_is_preserved_locally_with_owner_only_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            with patch.object(runner, "_observe_provider_termination", return_value={"status": "confirmed"}), \
                 patch.object(runner, "_publish_final_summary"):
                runner._finalize_provider_run({"status": "failed", "checks": {}},
                                             time.monotonic() + 2, path)
            self.assertEqual(json.loads(path.read_text())["status"], "failed")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_main_skips_placement_for_probe_but_rejects_hardware_before_remote(self):
        remote = types.SimpleNamespace(remote=lambda: {"status": "interactive_stdin_verified"})
        with patch.object(runner, "interactive_stdin_probe", remote), \
             patch("builtins.print") as output:
            runner.main(probe_interactive_stdin=True)
            output.assert_called_once()
        with patch.object(runner, "validate") as validate:
            with self.assertRaisesRegex(ValueError, "requires placement"):
                runner.main("invalid")
            validate.remote.assert_not_called()

    def test_cleanup_reaps_exited_direct_child_before_checking_its_group(self):
        process = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        time.sleep(0.1)
        self.assertIsNone(process.returncode)
        result = runner._cleanup_owned_groups(
            None, process, {}, deadline=time.monotonic() + 4)
        self.assertEqual(result["gateway"]["returncode"], 0)
        self.assertTrue(result["gateway"]["gone"])

    def test_deadline_clamps_sleep_and_expires(self):
        with patch.object(runner.time, "monotonic", return_value=10), \
             patch.object(runner.time, "sleep") as sleep:
            runner._deadline_sleep(5, 12)
            sleep.assert_called_once_with(2)
        with patch.object(runner.time, "monotonic", return_value=12):
            with self.assertRaises(TimeoutError):
                runner._deadline_sleep(1, 12)

    def test_runner_gateway_action_observes_slow_owned_process_exit(self):
        code = ("import signal,time,sys; "
                "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(10.2), sys.exit(0))); "
                "print('READY', flush=True); time.sleep(30)")
        gateway = subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                                   stdout=subprocess.PIPE, text=True)
        started = time.monotonic()
        try:
            self.assertEqual(gateway.stdout.readline().strip(), "READY")
            result = runner._handle_protocol_action(
                {"action": "stop_gateway"}, "worker", {}, gateway,
                time.monotonic() + 70)
            self.assertEqual(result["exit_status"], gateway.returncode)
            self.assertEqual(result["exit_status"], 0)
            self.assertGreaterEqual(time.monotonic() - started, 10)
        finally:
            if gateway.poll() is None:
                runner._stop_group(gateway)
            gateway.stdout.close()

    def test_protocol_eof_waits_for_acknowledged_child_and_rejects_early_eof(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(.35); raise SystemExit(0)"])
        started = time.monotonic()
        try:
            self.assertEqual(runner._wait_protocol_after_control_eof(
                child, started + 60, gateway_stop_acknowledged=True), 0)
            self.assertGreaterEqual(time.monotonic() - started, 0.3)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        with self.assertRaisesRegex(RuntimeError, "closed unexpectedly"):
            runner._wait_protocol_after_control_eof(
                child, time.monotonic() + 1, gateway_stop_acknowledged=False)

    def test_runner_control_rejects_foreign_worker_and_arbitrary_requests(self):
        foreign = {"pid": 123, "pgid": 123, "start_ticks": 1,
                   "owned_members": [], "ownership_status": "unknown"}
        with patch.object(runner.os, "killpg") as killpg:
            with self.assertRaisesRegex(RuntimeError, "not verified"):
                runner._handle_protocol_action(
                    {"action": "stop_failure_worker"}, "worker", {"worker": foreign},
                    None, time.monotonic() + 1)
            killpg.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Malformed protocol control request"):
            runner._handle_protocol_action({"action": "signal", "pgid": 123}, "worker", {},
                                           None, time.monotonic() + 1)

    def test_worker_port_matching_requires_exact_argument_and_gateway_ancestry(self):
        from src.serving_config import load_config
        config = load_config(Path(__file__).parents[1] / "configs/serving-a.json")
        worker = config.workers[0]
        port = worker.endpoint.rsplit(":", 1)[-1]
        leader = {"pid": 20, "ppid": 10, "pgid": 20, "start_ticks": 5,
                  "command": f"vllm serve --port {port} --model pinned"}
        gateway = {"pid": 10, "ppid": 1, "pgid": 10, "start_ticks": 4, "command": "uvicorn"}
        self.assertTrue(runner._has_exact_port(leader["command"], port))
        self.assertFalse(runner._has_exact_port(
            f"vllm serve --port {port}0 --model pinned", port))
        self.assertTrue(runner._is_gateway_descendant(leader, [gateway, leader], 10))
        self.assertFalse(runner._is_gateway_descendant(leader, [leader], 10))

    def test_worker_cleanup_refuses_reused_process_identity(self):
        row = {"pid": 123, "pgid": 123, "start_ticks": 5,
               "owned_members": [{"pid": 124, "pgid": 123, "start_ticks": 7}],
               "ownership_status": "verified"}
        with patch.object(runner, "_process_group_gone", return_value=False), \
             patch.object(runner, "_process_table", return_value=[
                 {"pid": 124, "pgid": 123, "start_ticks": 8}]), \
             patch.object(runner, "_process_start_ticks", return_value=8), \
             patch.object(runner.os, "killpg") as killpg:
            runner._cleanup_owned_groups(None, None, {"worker": row},
                                         deadline=time.monotonic() + 1)
        killpg.assert_not_called()

    def test_worker_cleanup_uses_live_verified_descendant_after_leader_exit(self):
        row = {"pid": 123, "pgid": 123, "start_ticks": 5,
               "owned_members": [{"pid": 124, "pgid": 123, "start_ticks": 7}],
               "ownership_status": "verified"}
        with patch.object(runner, "_process_group_gone", return_value=False), \
             patch.object(runner, "_process_table", return_value=[
                 {"pid": 124, "pgid": 123, "start_ticks": 7}]), \
             patch.object(runner, "_process_start_ticks", return_value=7), \
             patch.object(runner.os, "killpg") as killpg:
            runner._cleanup_owned_groups(None, None, {"worker": row},
                                         deadline=time.monotonic() + 1)
        self.assertTrue(killpg.called)

    def test_startup_failure_and_partial_case_failure_are_never_passes(self):
        startup = {"cases": []}
        runner._record_failure(startup, RuntimeError("worker failed"))
        self.assertEqual(startup["status"], "incomplete")
        self.assertEqual(startup["error"]["type"], "RuntimeError")
        partial = {"cases": [{"name": "case one"}]}
        runner._record_failure(partial, TimeoutError("deadline"))
        self.assertEqual(partial["status"], "failed")
        self.assertNotEqual(partial["status"], "completed")

    def test_run_placement_captures_startup_failure_before_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            def cleanup(*args, **kwargs):
                saved = json.loads(next(Path(directory).glob("*/summary-v1.json")).read_text())
                self.assertEqual(saved["status"], "incomplete")
                self.assertEqual(saved["error"]["message"], "cache missing")
                return {"protocol": None, "gateway": None, "worker_process_groups": {},
                        "worker_ownership_complete": True, "elapsed_seconds": 0.0}

            with patch.object(runner, "RUN_ROOT", Path(directory)), \
                 patch.object(runner.modal, "interact"), \
                 patch.object(runner, "_prepare_cache", side_effect=RuntimeError("cache missing")), \
                 patch.object(runner, "_cleanup_owned_groups", side_effect=cleanup), \
                 patch.object(runner, "_process_groups", return_value={}), \
                 patch.object(runner, "_gpu_processes", return_value=[]), \
                 patch.object(runner, "_gpu_snapshot", side_effect=RuntimeError("GPU unavailable")), \
                 patch.object(runner.result_volume, "commit"):
                result = runner.run_placement("A", "test-sha")
            saved = json.loads((Path(directory) / result["run_id"] / "summary-v1.json").read_text())
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(saved["error"]["message"], "cache missing")
            self.assertEqual(saved["repository_sha"], "test-sha")
            self.assertEqual(saved["cleanup"]["status"], "complete")

    def test_startup_failure_does_not_adopt_unowned_engine_process_group(self):
        from src.serving_config import load_config
        config = load_config(Path(__file__).parents[1] / "configs/serving-a.json")
        worker = config.workers[0]
        engine = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        gateway = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True)
        gateway_environment = {}
        self.addCleanup(lambda: runner._stop_process_group_id(engine.pid))
        devices = runner.validate_devices([
            {"name": "Tesla T4", "uuid": "GPU-00000000-0000-0000-0000-000000000001"},
            {"name": "Tesla T4", "uuid": "GPU-00000000-0000-0000-0000-000000000002"}])
        environment = {"image": runner.IMAGE_DIGEST,
                       "nvidia_smi": "GPU-00000000-0000-0000-0000-000000000001, Tesla T4, 1, 16, 2, driver\\n"
                                     "GPU-00000000-0000-0000-0000-000000000002, Tesla T4, 1, 16, 2, driver"}

        def process_rows(timeout=10):
            if engine.poll() is not None:
                return []
            return [{"pid": engine.pid, "ppid": os.getpid(), "pgid": engine.pid,
                     "start_ticks": runner._process_start_ticks(engine.pid),
                     "command": f"vllm serve {worker.model} --port {worker.endpoint.rsplit(':', 1)[-1]}"},
                    {"pid": gateway.pid, "ppid": 1, "pgid": gateway.pid,
                     "start_ticks": runner._process_start_ticks(gateway.pid), "command": "uvicorn"}]

        process_group_gone = runner._process_group_gone
        def group_gone(pgid):
            if pgid == engine.pid:
                return engine.poll() is not None
            return process_group_gone(pgid)

        cleanup_owned_groups = runner._cleanup_owned_groups
        def verify_checkpoint_before_cleanup(*args, **kwargs):
            saved = json.loads(next(Path(directory).glob("*/summary-v1.json")).read_text())
            self.assertEqual(saved["startup_metrics"]["workers"]["small-0"]["startup_log"],
                             "worker failed after loading checkpoint")
            return cleanup_owned_groups(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "RUN_ROOT", Path(directory)), \
             patch.object(runner, "PROJECT_ROOT", Path(__file__).parents[1]), \
             patch.object(runner.modal, "interact"), \
             patch.object(runner, "_prepare_cache", return_value={"models": "verified"}), \
             patch.object(runner, "_check_gateway_imports", return_value={"vllm": "0.33.0"}), \
             patch.object(sys, "stdin", types.SimpleNamespace(isatty=lambda: True)), \
             patch.object(runner, "_gpu_snapshot", side_effect=[(devices, environment),
                                                                   (devices, environment)]), \
             patch.object(runner, "_gateway_metrics", return_value={"workers": {
                 "small-0": {"startup_log": "worker failed after loading checkpoint"}}}), \
             patch.object(runner, "_process_table", side_effect=process_rows), \
             patch.object(runner, "_process_group_gone", side_effect=group_gone), \
             patch.object(runner, "_cleanup_owned_groups", side_effect=verify_checkpoint_before_cleanup), \
             patch.object(runner, "_process_groups", side_effect=lambda timeout=10: (
                 {engine.pid: engine.pid} if engine.poll() is None else {})), \
             patch.object(runner, "_gpu_processes", return_value=[]), \
             patch.object(runner.subprocess, "Popen", side_effect=lambda *args, **kwargs: (
                 gateway_environment.update(kwargs["env"]) or gateway)), \
             patch.object(runner.result_volume, "commit") as commit:
            commit.aio = AsyncMock()
            result = runner.run_placement("A", "test-sha")
            summary_text = (Path(directory) / result["run_id"] / "summary-v1.json").read_text()
        self.assertIsNone(result["worker_processes"][worker.id]["pgid"])
        configured_workers = config.workers
        credentials = [gateway_environment[row.service_token_env] for row in configured_workers]
        self.assertTrue(all(credentials))
        self.assertEqual(len(set(credentials)), len(configured_workers))
        for credential in credentials:
            self.assertNotIn(credential, summary_text)
        self.assertFalse(result["cleanup"]["worker_process_groups"][worker.id]["gone"])
        self.assertFalse(result["cleanup"]["worker_ownership_complete"])
        self.assertNotEqual(result["cleanup"]["status"], "complete")

    def test_expired_cache_preflight_never_launches_gateway(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "RUN_ROOT", Path(directory)), \
             patch.object(runner, "APP_BUDGET_SECONDS", 0.01), \
             patch.object(runner.modal, "interact"), \
             patch.object(runner, "_prepare_cache", side_effect=lambda: time.sleep(0.02)), \
             patch.object(runner, "_cleanup_owned_groups", return_value={
                 "protocol": None, "gateway": None, "worker_process_groups": {}, "elapsed_seconds": 0}), \
             patch.object(runner, "_process_groups", return_value={}), \
             patch.object(runner, "_gpu_processes", return_value=[]), \
             patch.object(runner, "_gpu_snapshot", side_effect=RuntimeError("expired")), \
             patch.object(runner.subprocess, "Popen") as popen, \
             patch.object(runner.result_volume, "commit"):
            result = runner.run_placement("A", "test-sha")
        popen.assert_not_called()
        self.assertNotEqual(result["status"], "completed")

    def _run_mocked_protocol(self, directory, protocol_status="completed", protocol_exit=0,
                             post_cleanup_probe_failure=False, provider_alias=False, startup_unavailable=False,
                             provider_conflict=False, runtime_model_override=None):
        from src.serving_config import load_config
        config = load_config(Path(__file__).parents[1] / "configs/serving-a.json")
        leaders = {row.id: 1001 + index for index, row in enumerate(config.workers)}
        apps = [{"pid": 2001 + index, "gpu_uuid": worker.gpu_uuid, "process_name": "python"}
                for index, worker in enumerate(config.workers)]
        metrics = {"workers": {worker.id: {"state": "ready", "ready_seconds_after_start": 1,
            "in_flight": 1}
            for index, worker in enumerate(config.workers)}, "uptime_seconds": 2,
            "worker_requests": {worker.id: {"completed": 0} for worker in config.workers}}

        if startup_unavailable:
            metrics["workers"][config.workers[0].id].update(
                state="unavailable", startup_error="RuntimeError: startup failed")

        def runner_config_revision(model):
            from src.vllm_engine import MODEL_SPECS
            return MODEL_SPECS[model]["revision"]

        class Response:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): return False

        class Process:
            next_pid = 3000
            gateway_process = None
            protocol_environment = None
            gateway_environment = None
            def __init__(self, args, **kwargs):
                self.args = args
                self.pid = Process.next_pid
                Process.next_pid += 1
                self.stdout = io.BytesIO()
                self.poll_count = 0
                self.returncode = None if "uvicorn" in args else protocol_exit
                self.control_holder = None
                if "--runner-control-fd" in args:
                    self.control_holder = socket.socket(
                        fileno=os.dup(int(args[args.index("--runner-control-fd") + 1])))
                if "uvicorn" in args:
                    Process.gateway_process = self
                    Process.gateway_environment = kwargs["env"]
                    for index, worker in enumerate(config.workers):
                        env = kwargs["env"]
                        evidence_dir = Path(env["INFERENCE_GPU_EVIDENCE_ROOT"]) / worker.id
                        evidence_dir.mkdir(parents=True)
                        record = {"schema_version": 1, "source": "vllm_initialized_cuda_context",
                                  "worker_id": worker.id,
                                  "model": runtime_model_override or worker.model,
                                  "revision": runner_config_revision(worker.model),
                                  "nonce": env["INFERENCE_GPU_EVIDENCE_NONCE"],
                                  "pid": apps[index]["pid"], "ppid": leaders[worker.id],
                                  "pgid": leaders[worker.id], "start_ticks": 456,
                                  "visible_device_count": 1, "cuda_ordinal": 0,
                                  "gpu_uuid": worker.gpu_uuid}
                        (evidence_dir / f"{apps[index]['pid']}.json").write_text(json.dumps(record))
                if "--output" in args:
                    Process.protocol_environment = kwargs["env"]
                    payload = {"status": protocol_status, "cases": [{"name": "partial"}],
                               "checks": {"ok": protocol_status == "completed"},
                               "lifecycle": {"cleanup": {"gateway_exit_status": -15}}}
                    Path(args[args.index("--output") + 1]).write_text(json.dumps(payload))
            def poll(self):
                self.poll_count += 1
                if "--output" in self.args and self.poll_count == 1:
                    return None
                if self.control_holder is not None:
                    self.control_holder.close()
                    self.control_holder = None
                if "--output" in self.args and Process.gateway_process is not None:
                    Process.gateway_process.returncode = -15
                return self.returncode
            def wait(self, timeout=None): return self.poll()

        cleanup = {"protocol": {"gone": True} if protocol_exit == 0 else {"gone": True},
                   "gateway": {"gone": True},
                   "worker_process_groups": {worker.id: {"gone": True} for worker in config.workers},
                   "worker_ownership_complete": True, "elapsed_seconds": 0.01}
        provider_apps = ([{"pid": 1, "gpu_uuid": row["gpu_uuid"],
                           "process_name": "/bin/dumb-init"} for row in apps]
                         if provider_alias else apps)
        if provider_conflict:
            provider_apps = [{**apps[0], "gpu_uuid": apps[1]["gpu_uuid"]}, apps[1]]
        gpu_rows = [provider_apps, []]
        group_rows = [{}, {}]
        integration_environment = {}
        def run_integration(*args, **kwargs):
            integration_environment.update(kwargs["env"])
            return subprocess.CompletedProcess(args[0], 0, "", "")
        with patch.object(runner, "RUN_ROOT", Path(directory)), \
             patch.object(runner, "PROJECT_ROOT", Path(__file__).parents[1]), \
             patch.object(runner.modal, "interact"), \
             patch.object(runner, "_prepare_cache", return_value={"models": "verified"}), \
             patch.object(runner, "_check_gateway_imports", return_value={"vllm": "0.33.0"}), \
             patch.object(runner, "_gpu_snapshot", side_effect=(
                 [(runner.validate_devices([{"name": "Tesla T4", "uuid": "GPU-00000000-0000-0000-0000-000000000001"},
                                            {"name": "Tesla T4", "uuid": "GPU-00000000-0000-0000-0000-000000000002"}]),
                   {"nvidia_smi": "GPU-00000000-0000-0000-0000-000000000001, Tesla T4, 1, 16, 2, driver\n"
                                  "GPU-00000000-0000-0000-0000-000000000002, Tesla T4, 1, 16, 2, driver",
                    "image": runner.IMAGE_DIGEST})] * (3 if post_cleanup_probe_failure else 4)
                  + ([RuntimeError("post-cleanup probe failed")] if post_cleanup_probe_failure else []))), \
             patch("src.gpu_runtime_evidence.process_start_ticks", return_value=456), \
             patch.object(runner, "_gateway_metrics", return_value=metrics), \
             patch.object(runner.urllib.request, "urlopen", return_value=Response()), \
             patch.object(runner, "_gpu_processes", side_effect=gpu_rows), \
             patch.object(runner, "_process_table", side_effect=lambda timeout=10: (
                 [{"pid": leaders[worker.id], "ppid": Process.gateway_process.pid,
                   "pgid": leaders[worker.id], "start_ticks": 456,
                   "command": f"python engine.py --port {worker.endpoint.rsplit(':', 1)[1]} --model pinned"}
                  for worker in config.workers]
                 + [{"pid": Process.gateway_process.pid, "ppid": 1,
                     "pgid": Process.gateway_process.pid, "start_ticks": 455, "command": "uvicorn"}]
                 + [{"pid": row["pid"], "ppid": leaders[worker.id], "pgid": leaders[worker.id],
                     "start_ticks": 456, "command": "python engine-child.py --api-key hidden"}
                    for worker, row in zip(config.workers, apps)])), \
             patch.object(runner, "_process_groups", side_effect=group_rows), \
             patch.object(runner, "_cleanup_owned_groups", side_effect=lambda *args, **kwargs:
                 self._checked_cleanup_checkpoint(directory, cleanup, startup_unavailable)), \
             patch("src.workload_spec.build_workload", return_value={"cases": [], "model": "test"}), \
             patch.object(runner.subprocess, "Popen", side_effect=Process), \
             patch.object(runner.subprocess, "run", side_effect=run_integration), \
             patch.object(sys, "stdin", types.SimpleNamespace(isatty=lambda: True)), \
             patch.object(runner.result_volume, "commit") as commit:
            commit.aio = AsyncMock()
            result = runner.run_placement("A", "mock-sha", "mock-source-sha")
        worker_token_names = {row.service_token_env for row in config.workers}
        if Process.protocol_environment is not None:
            gateway_token = Process.gateway_environment["INFERENCE_API_TOKEN"]
            for environment in (integration_environment, Process.protocol_environment):
                self.assertEqual(environment["INFERENCE_API_TOKEN"], gateway_token)
                self.assertFalse(worker_token_names & environment.keys())
        return result

    def _checked_cleanup_checkpoint(self, directory, cleanup, startup_unavailable):
        if startup_unavailable:
            saved = json.loads(next(Path(directory).glob("*/summary-v1.json")).read_text())
            self.assertEqual(saved["status"], "incomplete")
            self.assertEqual(saved["startup_metrics"]["workers"]["small-0"]["state"], "unavailable")
            self.assertIn("Workers failed startup", saved["error"]["message"])
        return cleanup

    def test_unavailable_worker_fails_without_waiting_and_checkpoints_before_cleanup(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, "_deadline_sleep") as sleep:
            result = self._run_mocked_protocol(directory, startup_unavailable=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["cases"], [])
        self.assertNotIn("gateway_ready", result["checks"])
        sleep.assert_not_called()

    def test_run_placement_stays_pending_until_provider_finalizer(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_mocked_protocol(directory)
            saved = json.loads((Path(directory) / result["run_id"] / "summary-v1.json").read_text())
            self.assertEqual(result["status"], "pending")
            self.assertEqual(result["provider_termination"]["status"], "unknown")
            self.assertEqual(result["source_bundle_sha256"], "mock-source-sha")
            self.assertTrue(result["checks"]["two_model_integration"])
            self.assertTrue(result["checks"]["eight_case_protocol"])
            self.assertEqual(saved["repository_sha"], "mock-sha")
            self.assertEqual(len(saved["worker_processes"]), 2)

    def test_provider_pid_one_alias_uses_actual_worker_runtime_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_mocked_protocol(directory, provider_alias=True)
        self.assertEqual(result["status"], "pending", result.get("error"))
        self.assertEqual({row["pid"] for row in result["gpu_processes_before_protocol"]}, {1})
        for row in result["worker_processes"].values():
            self.assertEqual(row["ownership_status"], "verified")
            self.assertEqual(row["provider_pid_mapping"], "unavailable")
            self.assertNotEqual(row["runtime_gpu_evidence"]["pid"], 1)
        self.assertNotIn(1, result["owned_compute_pids"])

    def test_runtime_identity_mismatch_is_checkpointed_without_nonce(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_mocked_protocol(
                directory, runtime_model_override="/not-the-pinned-model-snapshot")
            saved = json.loads((Path(directory) / result["run_id"] / "summary-v1.json").read_text())
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("fields: model", result["error"]["message"])
        diagnostic = saved["runtime_identity_diagnostics"]["small-0"]
        self.assertEqual(diagnostic["mismatched_fields"], ["model"])
        self.assertTrue(diagnostic["nonce_matches"])
        self.assertNotIn('"nonce"', json.dumps(diagnostic))

    def test_provider_correlated_wrong_gpu_is_not_overridden_by_runtime_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_mocked_protocol(directory, provider_conflict=True)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("configured UUID", result["error"]["message"])
        self.assertEqual(result["cases"], [])

    def test_provider_observer_stops_then_confirms_stopped_state(self):
        calls = []
        class ProviderApp:
            app_id = "ap-test"
            def __init__(self):
                async def stop(): calls.append("stop")
                async def info(*, refresh):
                    calls.append(("info", refresh))
                    return types.SimpleNamespace(app_id=self.app_id,
                        lifecycle=types.SimpleNamespace(state=types.SimpleNamespace(name="STOPPED", value="stopped")))
                self.stop = types.SimpleNamespace(aio=stop)
                self.info = types.SimpleNamespace(aio=info)
        with patch.object(runner, "app", ProviderApp()):
            evidence = runner._observe_provider_termination(runner.time.monotonic() + 2)
        self.assertEqual(evidence["status"], "confirmed")
        self.assertEqual(evidence["state"], "STOPPED")
        self.assertEqual(calls[0], "stop")
        self.assertEqual(calls[1], ("info", True))

    def test_final_summary_upload_never_publishes_completed_status(self):
        uploaded = {}
        summary = {"run_id": "run-1", "status": "completed",
                   "provider_termination": {"status": "confirmed", "state": "STOPPED"}}
        with patch.object(runner, "result_volume", fake_volume(uploaded)):
            runner._publish_final_summary(summary, runner.time.monotonic() + 2)
        persisted = json.loads(uploaded["/run-1/summary-v1.json"])
        self.assertEqual(persisted["provider_termination"]["state"], "STOPPED")
        self.assertEqual(persisted["status"], "pending")

    def test_hanging_final_summary_upload_respects_deadline(self):
        uploads = []
        async def hang_upload():
            uploads.append(True)
            await asyncio.Event().wait()
        summary = {"status": "pending", "run_id": "run-summary-hangs",
                   "provider_termination": {"status": "confirmed"}}
        evidence = {"status": "confirmed", "app_id": "ap-test", "state": "STOPPED"}
        started = time.monotonic()
        with patch.object(runner, "_observe_provider_termination", return_value=evidence), \
             patch.object(runner, "FINAL_SUMMARY_RESERVE_SECONDS", 0.03), \
             patch.object(runner, "result_volume", fake_volume({}, on_enter=hang_upload)):
            result = runner._finalize_provider_run(summary, deadline=started + 0.12)
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(len(uploads), 2)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("summary_persist_error", result["provider_termination"])

    def test_finalizer_keeps_unvalidated_run_incomplete(self):
        summary = {"status": "completed", "run_id": "run-1", "checks": {},
                   "cleanup": {"status": "complete"}}
        evidence = {"status": "confirmed", "app_id": "ap-test", "state": "STOPPED"}
        with patch.object(runner, "_observe_provider_termination", return_value=evidence), \
             patch.object(runner, "_publish_final_summary") as publish:
            result = runner._finalize_provider_run(summary, runner.time.monotonic() + 2)
        self.assertEqual(result["status"], "incomplete")
        publish.assert_called_once()

    def test_late_summary_upload_remains_incomplete_without_completion_write(self):
        artifacts = {}
        clock = [0]
        def on_write(path, payload):
            if path.endswith("summary-v1.json"):
                clock[0] = 2
        summary = {"status": "pending", "run_id": "run-late",
                   "provider_termination": {"status": "confirmed"}}
        evidence = {"status": "confirmed", "app_id": "ap-test", "state": "STOPPED"}
        with patch.object(runner, "_observe_provider_termination", return_value=evidence), \
             patch.object(runner, "result_volume", fake_volume(artifacts, on_write)), \
             patch.object(runner.time, "monotonic", side_effect=lambda: clock[0]):
            result = runner._finalize_provider_run(summary, deadline=1)
        persisted = json.loads(artifacts["/run-late/summary-v1.json"])
        self.assertEqual(persisted["status"], "incomplete")
        self.assertEqual(result["status"], "incomplete")
        self.assertNotIn("/run-late/completion-v1.json", artifacts)

    def test_confirmed_valid_run_completes_only_in_atomic_local_summary(self):
        artifacts = {}
        summary = {"status": "pending", "run_id": "run-complete",
                   "checks": {"models": True, "protocol": True},
                   "cleanup": {"status": "complete", "worker_ownership_complete": True,
                               "owned_compute_pids_remaining": [], "worker_process_groups": {},
                               "worker_pgid_members_after": {}, "protocol": None, "gateway": None}}
        evidence = {"status": "confirmed", "app_id": "ap-test", "state": "STOPPED"}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "_observe_provider_termination", return_value=evidence), \
             patch.object(runner, "result_volume", fake_volume(artifacts)):
            local_path = Path(directory) / "summary-v1.json"
            result = runner._finalize_provider_run(
                summary, runner.time.monotonic() + 10, local_path)
            self.assertEqual(json.loads(local_path.read_text())["status"], "completed")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(json.loads(artifacts["/run-complete/summary-v1.json"])["status"], "pending")

    def test_finalizer_never_starts_an_uncertain_completion_write(self):
        artifacts = {}
        writes = []
        summary = {"status": "pending", "run_id": "run-marker-late",
                   "provider_termination": {"status": "unknown"}}
        evidence = {"status": "confirmed", "app_id": "ap-test", "state": "STOPPED"}
        with patch.object(runner, "_observe_provider_termination", return_value=evidence), \
             patch.object(runner, "result_volume", fake_volume(
                 artifacts, lambda path, payload: writes.append((path, json.loads(payload))))):
            result = runner._finalize_provider_run(summary, deadline=runner.time.monotonic() + 10)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual([path for path, _ in writes], ["/run-marker-late/summary-v1.json"])
        self.assertEqual(writes[0][1]["status"], "incomplete")
        self.assertNotIn("/run-marker-late/completion-v1.json", artifacts)

    def test_provider_finalizer_keeps_run_pending_without_stop_evidence(self):
        summary = {"status": "pending", "run_id": "run-1", "provider_termination": {"status": "unknown"}}
        with patch.object(runner, "_observe_provider_termination", return_value={"status": "unknown"}), \
             patch.object(runner, "_publish_final_summary") as publish:
            result = runner._finalize_provider_run(summary, runner.time.monotonic() + 2)
        self.assertEqual(result["status"], "pending")
        publish.assert_called_once()

    def test_post_cleanup_gpu_probe_failure_prevents_completed_status(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_mocked_protocol(directory, post_cleanup_probe_failure=True)
            self.assertEqual(result["gpu_samples"][-1]["status"], "unknown")
            self.assertNotEqual(result["status"], "completed")
            self.assertEqual(result["provider_termination"]["status"], "unknown")

    def test_run_placement_protocol_failure_stays_failed_after_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_mocked_protocol(directory, protocol_status="failed", protocol_exit=1)
            saved = json.loads((Path(directory) / result["run_id"] / "summary-v1.json").read_text())
            self.assertEqual(result["status"], "failed", result.get("error"))
            self.assertNotIn("eight_case_protocol", result["checks"])
            self.assertEqual(saved["cases"], [{"name": "partial"}])

    def test_cleanup_probe_errors_are_saved_as_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "RUN_ROOT", Path(directory)), \
                 patch.object(runner.modal, "interact"), \
                 patch.object(runner, "_prepare_cache", side_effect=RuntimeError("startup failed")), \
                 patch.object(runner, "_cleanup_owned_groups", side_effect=RuntimeError("cleanup failed")), \
                 patch.object(runner, "_process_groups", side_effect=OSError("ps unavailable")), \
                 patch.object(runner, "_gpu_processes", side_effect=OSError("nvidia-smi unavailable")), \
                 patch.object(runner, "_gpu_snapshot", side_effect=RuntimeError("GPU unavailable")), \
                 patch.object(runner.result_volume, "commit"):
                result = runner.run_placement("D", "test-sha")
            saved = json.loads((Path(directory) / result["run_id"] / "summary-v1.json").read_text())
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(saved["cleanup"]["status"], "unknown")
            self.assertEqual(saved["cleanup"]["cleanup_coordinator_error_type"], "RuntimeError")
            self.assertEqual(saved["cleanup"]["process_table_error"], "OSError")

    def test_checkpoint_persists_partial_evidence_before_cleanup(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(runner.result_volume, "commit", create=True) as commit:
            commit.aio = AsyncMock()
            summary = {"status": "running", "cases": [], "cleanup": {"status": "running"}}
            path = runner._checkpoint(directory, summary)
            self.assertEqual(json.loads(path.read_text()), summary)
            commit.aio.assert_awaited_once()

    def test_cleanup_requires_gateway_protocol_and_worker_groups_gone(self):
        complete = {"status": "complete", "protocol": {"gone": True}, "gateway": {"gone": True},
                    "worker_process_groups": {"small-0": {"gone": True}},
                    "worker_pgid_members_after": {"small-0": []},
                    "worker_ownership_complete": True,
                    "owned_compute_pids_remaining": []}
        self.assertTrue(runner._cleanup_complete(complete))
        for key, value in (("gateway", {"gone": False}),
                           ("worker_process_groups", {"small-0": {"gone": False}}),
                           ("worker_pgid_members_after", {"small-0": [123]}),
                           ("owned_compute_pids_remaining", [123])):
            broken = {**complete, key: value}
            self.assertFalse(runner._cleanup_complete(broken), key)
        self.assertFalse(runner._cleanup_complete({"status": "unknown"}))
        unverified = {**complete, "worker_ownership_complete": False}
        self.assertFalse(runner._cleanup_complete(unverified))

    def test_log_evidence_is_bounded(self):
        sanitized = runner._sanitize_log(b"x" * 20000)
        self.assertLessEqual(len(sanitized), runner.LOG_TAIL_BYTES)

    def test_log_evidence_redacts_credentials_in_retained_tail(self):
        sanitized = runner._sanitize_log(
            b"Authorization: Bearer abcdef123456\nAPI_TOKEN=secret-value\n")
        self.assertNotIn(b"abcdef123456", sanitized)
        self.assertNotIn(b"secret-value", sanitized)

    def test_interactive_child_inherits_a_terminal_and_receives_stdin(self):
        master, slave = pty.openpty()
        try:
            process = subprocess.Popen(
                [sys.executable, "-c", "import sys; print(sys.stdin.isatty(), flush=True); print(input())"],
                stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            os.close(slave)
            slave = -1
            os.write(master, b"continue\n")
            output, _ = process.communicate(timeout=3)
            self.assertEqual(process.returncode, 0)
            self.assertIn("True", output)
            self.assertIn("continue", output)
        finally:
            os.close(master)
            if slave >= 0:
                os.close(slave)

    def test_log_drainer_flushes_short_interactive_prompt_before_input(self):
        with tempfile.TemporaryDirectory() as directory:
            master, slave = pty.openpty()
            try:
                process = subprocess.Popen(
                    [sys.executable, "-u", "-c", "print('PROMPT', flush=True); input()"],
                    stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                os.close(slave)
                slave = -1
                output_path = Path(directory) / "child.log"
                output_path.touch()
                thread = __import__("threading").Thread(
                    target=runner._drain_output, args=(process.stdout, output_path), daemon=True)
                thread.start()
                deadline = runner.time.monotonic() + 3
                while (runner.time.monotonic() < deadline
                       and "PROMPT" not in output_path.read_text(errors="replace")):
                    __import__("time").sleep(0.02)
                self.assertIn("PROMPT", output_path.read_text(errors="replace"))
                os.write(master, b"\n")
                self.assertEqual(process.wait(timeout=3), 0)
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
            finally:
                os.close(master)
                if slave >= 0:
                    os.close(slave)

    def test_owned_process_group_cleanup_escalates_and_records_gone_state(self):
        calls = []
        existence = iter((False, True, True, True))
        def exists(pgid):
            return next(existence)
        def killpg(pgid, sig):
            calls.append((pgid, sig))
        process = types.SimpleNamespace(pid=1234, returncode=None, poll=lambda: None)
        with patch.object(runner, "_process_group_gone", side_effect=exists), \
             patch.object(runner.os, "killpg", side_effect=killpg), \
             patch.object(runner.time, "monotonic", side_effect=[0, 1, 2, 3, 4]), \
             patch.object(runner.time, "sleep"):
            evidence = runner._stop_group(process)
        self.assertTrue(evidence["gone"])
        self.assertTrue(evidence["term_sent"])
        self.assertEqual(calls[0], (1234, runner.signal.SIGTERM))



if __name__ == "__main__":
    unittest.main()
