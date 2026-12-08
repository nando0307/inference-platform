import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.live_placement_experiment import REQUIRED_CHECKS


ROOT = Path(__file__).resolve().parents[1]


class ModalLivePlacementTests(unittest.TestCase):
    def test_timeout_stops_child_even_when_checkpoint_fails(self):
        modal = types.ModuleType("modal")
        modal.App = lambda _name: types.SimpleNamespace(
            function=lambda **_kwargs: lambda function: function,
            local_entrypoint=lambda: lambda function: function)
        static = types.ModuleType("modal_two_gpu_validation")
        static.image = static.cache_volume = object()
        static.PROJECT_ROOT = ROOT
        static._prepare_cache = lambda: {}
        static._check_gateway_imports = lambda: None
        static._gpu_snapshot = lambda **_kwargs: ([
            {"uuid": "GPU-00000000-0000-0000-0000-000000000001", "cuda_ordinal": 0,
             "name": "Tesla T4"},
            {"uuid": "GPU-00000000-0000-0000-0000-000000000002", "cuda_ordinal": 1,
             "name": "Tesla T4"},
        ], {"test": True})

        def render_config(template, output, devices):
            config = json.loads(Path(template).read_text(encoding="utf-8"))
            host = next(iter(config["hosts"]))
            config["hosts"][host]["gpu_uuids"] = [row["uuid"] for row in devices]
            for worker in config["workers"]:
                worker["gpu_uuid"] = devices[worker["cuda_device"]]["uuid"]
            Path(output).write_text(json.dumps(config), encoding="utf-8")
            return None, "digest"

        static.render_config = render_config
        static._record_failure = lambda summary, error: summary.update(status="incomplete")
        checkpoints = 0

        async def commit():
            nonlocal checkpoints
            checkpoints += 1
            if checkpoints == 2:
                raise OSError("evidence volume full")

        static.result_volume = types.SimpleNamespace(commit=types.SimpleNamespace(aio=commit))
        process = types.SimpleNamespace(pid=123, poll=lambda: None,
            wait=Mock(side_effect=subprocess.TimeoutExpired("wait", 1)))
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "modal": modal, "modal_two_gpu_validation": static}), patch(
                "src.vllm_engine.stop_process_group") as stop, patch("subprocess.Popen", return_value=process):
            static.RUN_ROOT = Path(directory)
            with patch("importlib.metadata.version", return_value="test"):
                spec = importlib.util.spec_from_file_location("modal_live_placement_test", ROOT / "modal_live_placement.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                result = module.validate("round-trip", "commit", "source")
        self.assertEqual(stop.call_count, 2, result)
        stop.assert_called_with(process)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(checkpoints, 3)

        valid_checks = {name: True for name in REQUIRED_CHECKS["round-trip"]}
        self.assertTrue(module._required_checks_passed({
            "scenario": "round-trip", "checks": valid_checks}))
        self.assertFalse(module._required_checks_passed({
            "scenario": "round-trip", "checks": {}}))
        invalid_checks = dict(valid_checks)
        invalid_checks["cleanup_complete"] = "true"
        self.assertFalse(module._required_checks_passed({
            "scenario": "round-trip", "checks": invalid_checks}))

    def test_both_preflight_scenarios_do_not_call_modal_remote(self):
        modal = types.ModuleType("modal")
        modal.App = lambda _name: types.SimpleNamespace(
            function=lambda **_kwargs: lambda function: function,
            local_entrypoint=lambda: lambda function: function)
        static = types.ModuleType("modal_two_gpu_validation")
        static.image = static.cache_volume = static.result_volume = object()
        static.PROJECT_ROOT = ROOT
        static.source_bundle_hash = lambda: "fixture-source-hash"
        spec = importlib.util.spec_from_file_location(
            "modal_live_placement_preflight_test", ROOT / "modal_live_placement.py")
        with patch.dict(sys.modules, {"modal": modal, "modal_two_gpu_validation": static}):
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            remote = Mock(side_effect=AssertionError("preflight attempted a Modal allocation"))
            module.validate.remote = remote
            for scenario in ("round-trip", "compensation"):
                output = io.StringIO()
                with patch("sys.stdout", output):
                    module.main(scenario=scenario, preflight=True)
                packet = json.loads(output.getvalue())
                self.assertEqual(packet["scenario"], scenario)
                self.assertEqual(packet["preflight"]["acceptance_id"], "live-db-t4-v2")
                self.assertFalse(packet["allocation_started"])
            remote.assert_not_called()
