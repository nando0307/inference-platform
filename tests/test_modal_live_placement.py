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

ROUND_TRIP_CHECKS = {
    "initial_D", "warmups_valid", "added_replica_ready", "no_precommit_admission",
    "B_membership", "added_replica_served", "drain_overlap_completed",
    "no_admission_after_drain", "added_generation_retired_once", "retained_identities",
    "restored_D", "all_requests_valid", "evidence_within_bounds", "cleanup_complete",
}
COMPENSATION_CHECKS = {
    "initial_D", "warmups_valid", "failure_injected_after_readiness",
    "activation_not_committed", "executor_rolled_back", "journal_rolled_back",
    "fresh_D_after_compensation", "added_replica_never_served",
    "added_generation_retired_once", "retained_identities", "restored_D",
    "all_requests_valid", "evidence_within_bounds", "cleanup_complete",
}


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

        for scenario, required in (("round-trip", ROUND_TRIP_CHECKS),
                                   ("compensation", COMPENSATION_CHECKS)):
            valid_checks = {name: True for name in required}
            self.assertTrue(module._required_checks_passed({
                "scenario": scenario, "checks": valid_checks}))
            for name in required:
                invalid_checks = dict(valid_checks)
                del invalid_checks[name]
                self.assertFalse(module._required_checks_passed({
                    "scenario": scenario, "checks": invalid_checks}), name)
                invalid_checks[name] = "true"
                self.assertFalse(module._required_checks_passed({
                    "scenario": scenario, "checks": invalid_checks}), name)

    def test_local_finalization_requires_provider_stop_and_persistence(self):
        modal = types.ModuleType("modal")
        modal.App = lambda _name: types.SimpleNamespace(
            function=lambda **_kwargs: lambda function: function,
            local_entrypoint=lambda: lambda function: function)
        static = types.ModuleType("modal_two_gpu_validation")
        static.image = static.cache_volume = static.result_volume = object()
        static.ROOT = static.PROJECT_ROOT = ROOT
        static.app = object()
        static.RESULT_VOLUME = "cpu-fixture"
        static.source_bundle_hash = lambda: "fixture-hash"
        observed = []
        saved = []
        static._observe_provider_termination = lambda _deadline: observed.append(True) or {
            "status": "confirmed"}
        static._write_local_final_summary = lambda result, _deadline: saved.append(dict(result))
        spec = importlib.util.spec_from_file_location(
            "modal_live_placement_finalization_test", ROOT / "modal_live_placement.py")
        with patch.dict(sys.modules, {"modal": modal, "modal_two_gpu_validation": static}):
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            valid = {name: True for name in ROUND_TRIP_CHECKS}
            remote = {
                "scenario": "round-trip", "status": "pending", "checks": valid,
                "evidence_commit": "committed", "cleanup": {"status": "complete"},
            }
            module.validate.remote = Mock(return_value=dict(remote))
            with patch("subprocess.check_output", return_value="fixture-commit"), \
                 patch("builtins.input", return_value="RUN-LIVE"), \
                 patch("sys.stdout", io.StringIO()):
                module.main(approved_cost="fixture-only")
                self.assertEqual(saved[-1]["status"], "completed")
                for defect in ("missing", "string", "provider_stop", "remote_failure", "malformed"):
                    observed.clear()
                    faulty = dict(remote)
                    faulty["checks"] = dict(valid)
                    if defect == "missing":
                        del faulty["checks"]["initial_D"]
                    elif defect == "string":
                        faulty["checks"]["initial_D"] = "true"
                    elif defect == "remote_failure":
                        module.validate.remote = Mock(side_effect=OSError("remote failure"))
                    elif defect == "malformed":
                        module.validate.remote = Mock(return_value=None)
                    if defect not in ("remote_failure", "malformed"):
                        module.validate.remote = Mock(return_value=faulty)
                    if defect == "provider_stop":
                        static._observe_provider_termination = Mock(
                            side_effect=OSError("provider stop observation failed"))
                    with self.assertRaises(SystemExit):
                        module.main(approved_cost="fixture-only")
                    self.assertEqual(saved[-1]["status"], "incomplete")
                    if defect == "provider_stop":
                        static._observe_provider_termination.assert_called_once()
                    else:
                        self.assertTrue(observed)
                    static._observe_provider_termination = lambda _deadline: observed.append(True) or {
                        "status": "confirmed"}
                static._write_local_final_summary = Mock(side_effect=OSError("disk full"))
                module.validate.remote = Mock(return_value=dict(remote))
                with self.assertRaises(OSError):
                    module.main(approved_cost="fixture-only")
                static._write_local_final_summary.assert_called_once()
                self.assertTrue(observed)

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
