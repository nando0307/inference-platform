import importlib.util
from importlib.metadata import PackageNotFoundError, version as installed_version
import io
from contextlib import contextmanager
import json
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from click.testing import CliRunner

from src import live_placement_experiment

ROUND_TRIP_CHECKS = {
    "initial_D", "warmups_valid", "added_replica_ready", "no_precommit_admission",
    "B_membership", "added_replica_served", "drain_overlap_completed",
    "D_to_B_continuity", "B_to_D_large_continuity", "removal_succeeded",
    "no_admission_after_drain", "added_generation_retired_once", "retained_identities",
    "restored_D", "all_requests_valid", "evidence_within_bounds", "cleanup_complete",
}
COMPENSATION_CHECKS = {
    "initial_D", "warmups_valid", "failure_injected_after_readiness",
    "compensation_continuity",
    "activation_not_committed", "executor_rolled_back", "journal_rolled_back",
    "fresh_D_after_compensation", "added_replica_never_served",
    "added_generation_retired_once", "retained_identities", "restored_D",
    "all_requests_valid", "evidence_within_bounds", "cleanup_complete",
}


ROOT = Path(__file__).resolve().parents[1]


def fixture_package_version(name):
    if name == "modal":
        raise PackageNotFoundError(name)
    return "1.0.0" if name == "vllm" else installed_version(name)


class ModalLivePlacementTests(unittest.TestCase):
    def test_modal_cli_preflight_dispatch_without_allocation(self):
        from modal.cli.entry_point import entrypoint_cli

        @contextmanager
        def local_run(*_args, **_kwargs):
            yield

        with patch("modal.cli.run.run_app", side_effect=local_run), \
             patch("modal.functions.Function.remote", side_effect=AssertionError("GPU allocation")) as remote, \
             patch("socket.socket.connect", side_effect=AssertionError("network access")), \
             patch("socket.create_connection", side_effect=AssertionError("network access")):
            for scenario in ("round-trip", "compensation"):
                result = CliRunner().invoke(entrypoint_cli, [
                    "run", str(ROOT / "modal_live_placement.py"),
                    "--scenario", scenario, "--preflight",
                ])
                self.assertIsNone(result.exception, result.output)
                packet = json.loads(result.output)
                self.assertEqual(packet["scenario"], scenario)
                self.assertEqual(packet["acceptance_id"], "live-db-t4-v2")
                self.assertIs(packet["allocation_started"], False)
                self.assertEqual(packet["preflight"]["scenario"], scenario)
            remote.assert_not_called()

    def test_stalled_checkpoint_cannot_claim_committed_evidence(self):
        modal = types.ModuleType("modal")
        modal.App = lambda _name: types.SimpleNamespace(
            function=lambda **_kwargs: lambda function: function,
            local_entrypoint=lambda: lambda function: function)
        static = types.ModuleType("modal_two_gpu_validation")
        static.image = static.cache_volume = object()
        entered = threading.Event()
        release = threading.Event()
        commits = []

        async def commit():
            commits.append(True)

        def stalled_fsync(_fd):
            entered.set()
            release.wait(2)

        static.result_volume = types.SimpleNamespace(commit=types.SimpleNamespace(aio=commit))
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "modal": modal, "modal_two_gpu_validation": static}), \
             patch("subprocess.Popen", side_effect=AssertionError("worker started")) as start, \
             patch("os.fsync", side_effect=stalled_fsync):
            static.RUN_ROOT = Path(directory)
            spec = importlib.util.spec_from_file_location(
                "modal_live_placement_stalled_write_test", ROOT / "modal_live_placement.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.BUDGET = 0.3
            module.FINAL_CHECKPOINT_RESERVE = 0.05
            workers = []
            real_thread = threading.Thread

            def track_thread(*args, **kwargs):
                worker = real_thread(*args, **kwargs)
                workers.append(worker)
                return worker

            module.Thread = track_thread
            try:
                result = module.validate("round-trip", "commit", "source")
                self.assertTrue(entered.is_set())
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["evidence_commit"], "unknown")
                self.assertEqual(result["failure"]["code"], "runner_failed")
                self.assertFalse(commits)
                start.assert_not_called()
            finally:
                release.set()
                for worker in workers:
                    worker.join()

    def test_blocked_remote_preparation_checkpoints_without_starting_workers(self):
        for blocked_step in ("cache", "imports", "gpu", "config"):
            with self.subTest(step=blocked_step), tempfile.TemporaryDirectory() as directory:
                entered = threading.Event()
                release = threading.Event()
                commits = []
                modal = types.ModuleType("modal")
                modal.App = lambda _name: types.SimpleNamespace(
                    function=lambda **_kwargs: lambda function: function,
                    local_entrypoint=lambda: lambda function: function)
                static = types.ModuleType("modal_two_gpu_validation")
                static.image = static.cache_volume = object()
                static.RUN_ROOT = Path(directory)
                static.PROJECT_ROOT = ROOT

                def wait_at(step):
                    if step == blocked_step:
                        entered.set()
                        release.wait(2)
                        raise RuntimeError("fixture preparation released")

                def cache():
                    wait_at("cache")
                    return {}

                def imports():
                    wait_at("imports")

                def gpu(**_kwargs):
                    wait_at("gpu")
                    return [], {}

                def render(_template, output, _devices):
                    self.assertEqual(Path(output).stat().st_mode & 0o777, 0o600)
                    wait_at("config")
                    Path(output).write_text("{}", encoding="utf-8")
                    return None, "digest"

                async def commit():
                    commits.append(True)

                static._prepare_cache = cache
                static._check_gateway_imports = imports
                static._gpu_snapshot = gpu
                static.render_config = render
                static.result_volume = types.SimpleNamespace(commit=types.SimpleNamespace(aio=commit))
                with patch.dict(sys.modules, {"modal": modal, "modal_two_gpu_validation": static}), \
                     patch("subprocess.Popen", side_effect=AssertionError("worker started")) as start, \
                     patch("importlib.metadata.version", side_effect=fixture_package_version):
                    spec = importlib.util.spec_from_file_location(
                        "modal_live_placement_preparation_test", ROOT / "modal_live_placement.py")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    module.BUDGET = 1.0
                    module.FINAL_CHECKPOINT_RESERVE = 0.15
                    try:
                        result = module.validate("round-trip", "commit", "source")
                        self.assertTrue(entered.is_set())
                        self.assertEqual(result["status"], "incomplete")
                        self.assertEqual(result["failure"]["code"], "timeout")
                        self.assertGreaterEqual(len(commits), 2)
                        persisted = json.loads((static.RUN_ROOT / result["run_id"] /
                                                "summary-v1.json").read_text(encoding="utf-8"))
                        self.assertEqual(persisted["status"], "incomplete")
                        self.assertEqual(persisted["evidence_commit"], "commit_pending")
                        start.assert_not_called()
                    finally:
                        release.set()

    def test_checkpoint_failure_stops_child(self):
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
            self.assertEqual(Path(output).stat().st_mode & 0o777, 0o600)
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
            if checkpoints == 3:
                raise OSError("evidence volume full")

        static.result_volume = types.SimpleNamespace(commit=types.SimpleNamespace(aio=commit))
        process = types.SimpleNamespace(pid=123, poll=lambda: None,
            wait=Mock(side_effect=subprocess.TimeoutExpired("wait", 1)))
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "modal": modal, "modal_two_gpu_validation": static}), patch(
                "src.vllm_engine.stop_process_group") as stop, patch("subprocess.Popen", return_value=process):
            static.RUN_ROOT = Path(directory)
            with patch("importlib.metadata.version", side_effect=fixture_package_version):
                spec = importlib.util.spec_from_file_location("modal_live_placement_test", ROOT / "modal_live_placement.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                result = module.validate("round-trip", "commit", "source")
        self.assertEqual(stop.call_count, 2, result)
        stop.assert_called_with(process)
        self.assertEqual(result["status"], "incomplete")
        self.assertGreaterEqual(checkpoints, 2)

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

    def test_remote_cleanup_requires_independent_process_and_gpu_observations(self):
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
            {"uuid": f"GPU-00000000-0000-0000-0000-00000000000{index + 1}",
             "cuda_ordinal": index, "name": "Tesla T4"}
            for index in (0, 1)], {})

        def render_config(template, output, devices):
            self.assertEqual(Path(output).stat().st_mode & 0o777, 0o600)
            config = json.loads(Path(template).read_text(encoding="utf-8"))
            config["hosts"]["local"]["gpu_uuids"] = [row["uuid"] for row in devices]
            for worker in config["workers"]:
                worker["gpu_uuid"] = devices[worker["cuda_device"]]["uuid"]
            Path(output).write_text(json.dumps(config), encoding="utf-8")
            return None, "fixture-digest"

        static.render_config = render_config

        async def commit():
            return None

        static.result_volume = types.SimpleNamespace(commit=types.SimpleNamespace(aio=commit))
        spec = importlib.util.spec_from_file_location(
            "modal_live_placement_cleanup_test", ROOT / "modal_live_placement.py")
        original_iterdir = Path.iterdir
        original_read_text = Path.read_text
        real_popen = subprocess.Popen
        for defect in ("none", "gpu_process", "gpu_error", "proc_error", "survivor", "sigterm",
                       "unrequested_sigterm", "unconfirmed_stop", "timeout",
                       "child_nonzero", "child_nonzero_real", "child_success_real", "child_incomplete"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory, \
                 patch.dict(sys.modules, {"modal": modal, "modal_two_gpu_validation": static}):
                static.RUN_ROOT = Path(directory)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                process = types.SimpleNamespace(pid=123, returncode=(
                    -15 if defect == "unrequested_sigterm" else 1 if defect == "child_nonzero" else 0))
                if defect in ("sigterm", "unconfirmed_stop", "timeout"):
                    process.returncode = None
                process.poll = lambda: process.returncode
                process.wait = Mock(return_value=process.returncode)

                def start(command, **_kwargs):
                    self.assertEqual(_kwargs["stderr"], subprocess.STDOUT)
                    self.assertEqual(_kwargs["stdout"].name.endswith("child.log"), True)
                    self.assertEqual(Path(_kwargs["stdout"].name).stat().st_mode & 0o777, 0o600)
                    output = Path(command[command.index("--output") + 1])
                    payload = json.dumps({
                        "status": "incomplete" if defect == "child_incomplete" else "pending",
                        "checks": {name: True for name in ROUND_TRIP_CHECKS},
                        "worker_runtime_identity": {"small-0:0": {"pgid": 124}},
                        "cleanup": {"lifecycle_pins": 0, "lifecycle_lock_released": True,
                                    "quarantined_workers": [], "cleanup_failed_workers": []},
                    })
                    if defect in ("child_nonzero_real", "child_success_real"):
                        return real_popen([sys.executable, "-c",
                            "import sys; from pathlib import Path; p = Path(sys.argv[1]); "
                            "p.mkdir(mode=0o700); (p / 'experiment.json').write_text(sys.argv[2]); "
                            "raise SystemExit(int(sys.argv[3]))", str(output), payload,
                            "0" if defect == "child_success_real" else "7"],
                            cwd=_kwargs["cwd"], start_new_session=True, close_fds=True,
                            stdout=_kwargs["stdout"], stderr=_kwargs["stderr"])
                    output.mkdir(mode=0o700)
                    (output / "experiment.json").write_text(payload, encoding="utf-8")
                    return process

                def proc_entries(path):
                    if str(path) == "/proc":
                        if defect == "proc_error":
                            raise OSError("proc unavailable")
                        return [Path("/proc/123")] if defect in ("survivor", "timeout") else []
                    return original_iterdir(path)

                def proc_text(path, *args, **kwargs):
                    if str(path) == "/proc/123/stat":
                        return "123 (python) S 1 123 123 0"
                    return original_read_text(path, *args, **kwargs)

                def gpu_sample(*args, **kwargs):
                    self.assertEqual(args[0], ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                               "--format=csv,noheader,nounits"])
                    self.assertTrue(kwargs["check"])
                    if defect == "gpu_error":
                        raise OSError("GPU observation unavailable")
                    return types.SimpleNamespace(
                        stdout="123, GPU-00000000-0000-0000-0000-000000000001\n"
                        if defect == "gpu_process" else "")

                def stop(child):
                    if defect == "unconfirmed_stop":
                        return {"stopped": False}
                    child.returncode = -15
                    return {"stopped": True}

                if defect == "timeout":
                    expired = [False]
                    module.time = types.SimpleNamespace(
                        monotonic=lambda: 1669 if expired[0] else 100)
                    counter = 0

                    async def expire_after_child_checkpoint():
                        nonlocal counter
                        counter += 1
                        if counter == 3:
                            expired[0] = True

                    static.result_volume = types.SimpleNamespace(
                        commit=types.SimpleNamespace(aio=expire_after_child_checkpoint))
                elif defect in ("sigterm", "unconfirmed_stop"):
                    counter = 0

                    async def fail_second_commit():
                        nonlocal counter
                        counter += 1
                        if counter == 3:
                            raise OSError("fixture commit failure")

                    static.result_volume = types.SimpleNamespace(
                        commit=types.SimpleNamespace(aio=fail_second_commit))
                else:
                    static.result_volume = types.SimpleNamespace(commit=types.SimpleNamespace(aio=commit))
                with patch("subprocess.Popen", side_effect=start), \
                     patch("subprocess.run", side_effect=gpu_sample), \
                     patch("src.vllm_engine.stop_process_group", side_effect=stop), \
                     patch.object(Path, "iterdir", new=proc_entries), \
                     patch.object(Path, "read_text", new=proc_text), \
                     patch("importlib.metadata.version", side_effect=fixture_package_version):
                    result = module.validate("round-trip", "commit", "source")
                if defect in ("none", "child_success_real"):
                    self.assertEqual(result["gateway_child"]["exit_code"], 0)
                    self.assertEqual(result["experiment"]["status"], "pending")
                    self.assertEqual(result["status"], "pending")
                    self.assertEqual(result["cleanup"]["status"], "complete")
                    persisted = json.loads((static.RUN_ROOT / result["run_id"] /
                                            "summary-v1.json").read_text(encoding="utf-8"))
                    self.assertEqual(persisted["evidence_commit"], "commit_pending")
                    self.assertEqual(persisted["status"], "pending")
                    self.assertEqual(result["evidence_commit"], "committed")
                else:
                    self.assertEqual(result["status"], "incomplete", result)
                    expected_cleanup = "complete" if defect in ("sigterm", "child_incomplete") else "unknown"
                    self.assertEqual(result["cleanup"]["status"], expected_cleanup, result)
                    if defect in ("child_nonzero", "child_nonzero_real"):
                        self.assertEqual(result["gateway_child"]["exit_code"],
                                         7 if defect == "child_nonzero_real" else 1)
                        self.assertEqual(result["experiment"]["status"], "pending")
                    if defect == "child_incomplete":
                        self.assertEqual(result["gateway_child"]["exit_code"], 0)
                        self.assertEqual(result["experiment"]["status"], "incomplete")
                    if defect == "gpu_process":
                        self.assertEqual(len(result["cleanup_observation"]["gpu_compute_processes"]), 1)
                    if defect == "gpu_error":
                        self.assertEqual(result["cleanup_observation"]["gpu_process_observation_error"], "OSError")
                    if defect in ("survivor", "timeout"):
                        self.assertEqual(result["cleanup_observation"]["process_groups"][123], [123])
                    if defect == "timeout":
                        self.assertEqual(result["failure"]["code"], "timeout")
                        self.assertTrue(result["runner_requested_child_stop"])
                        self.assertIs(result["child_stop"]["stopped"], True)
                        self.assertEqual(counter, 3)
                        self.assertEqual(result["evidence_commit"], "unknown")
                        self.assertEqual(result["evidence_commit_error"], "TimeoutError")

    def test_local_finalization_requires_provider_stop_and_persistence(self):
        modal = types.ModuleType("modal")
        modal.App = lambda _name: types.SimpleNamespace(
            function=lambda **_kwargs: lambda function: function,
            local_entrypoint=lambda: lambda function: function)
        static = types.ModuleType("modal_two_gpu_validation")
        static.image = static.cache_volume = static.result_volume = object()
        static.ROOT = ROOT
        static.PROJECT_ROOT = ROOT / "container-only"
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
            module.validate.remote = Mock(side_effect=AssertionError("GPU allocation"))
            for scenario in ("round-trip", "compensation"):
                with patch("socket.socket.connect", side_effect=AssertionError("network")), \
                     patch("socket.create_connection", side_effect=AssertionError("network")), \
                     patch("sys.stdout", new_callable=io.StringIO) as output:
                    module.main(scenario=scenario, preflight=True)
                packet = json.loads(output.getvalue())
                self.assertEqual(packet["scenario"], scenario)
                self.assertEqual(packet["preflight"]["acceptance_id"], "live-db-t4-v2")
                self.assertFalse(packet["allocation_started"])
            module.validate.remote.assert_not_called()
            valid = {name: True for name in ROUND_TRIP_CHECKS}
            remote = {
                "scenario": "round-trip", "run_id": "fixture-run", "status": "pending",
                "checks": valid, "evidence_commit": "committed", "cleanup": {"status": "complete"},
                "provider_termination": {"status": "unknown"},
                "request_rows": [{"request_id": "private-request"}],
                "event_rows": [{"event": "private-event"}],
                "snapshots": [{"worker": "private-worker"}],
            }
            module.validate.remote = Mock(return_value=dict(remote))
            with patch("subprocess.check_output", return_value="fixture-commit"), \
                 patch("builtins.input", return_value="RUN-LIVE"), \
                 patch("sys.stdout", new_callable=io.StringIO) as output:
                module.main(approved_cost="fixture-only")
                self.assertEqual(saved[-1]["status"], "completed")
                receipt = json.loads(output.getvalue().splitlines()[-1])
                self.assertEqual(receipt["status"], "completed")
                self.assertEqual(receipt["evidence_commit"], "committed")
                self.assertNotIn("private-request", output.getvalue())
                self.assertNotIn("private-event", output.getvalue())
                self.assertNotIn("private-worker", output.getvalue())
                for defect in ("missing", "string", "provider_stop", "remote_failure", "malformed",
                               "missing_run_id", "invalid_run_id", "invalid_cleanup", "invalid_checks",
                               "invalid_provider"):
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
                    elif defect == "missing_run_id":
                        del faulty["run_id"]
                    elif defect == "invalid_run_id":
                        faulty["run_id"] = "../escape"
                    elif defect == "invalid_cleanup":
                        faulty["cleanup"] = None
                    elif defect == "invalid_checks":
                        faulty["checks"] = None
                    elif defect == "invalid_provider":
                        faulty["provider_termination"] = None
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

    def test_child_command_prints_receipt_not_raw_artifacts(self):
        child_module = live_placement_experiment

        raw = {"status": "pending",
               "request_rows": [{"request_id": "private-request"}],
               "event_rows": [{"event": "private-event"}],
               "snapshots": [{"worker": "private-worker"}]}
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "argv", [
                "live_placement_experiment", "--config-b", str(ROOT / "configs/serving-b.json"),
                "--config-d", str(ROOT / "configs/serving-d.json"), "--scenario", "round-trip",
                "--output", directory]), patch.object(child_module, "experiment",
                new_callable=AsyncMock, return_value=raw), \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            child_module.main()
        self.assertEqual(json.loads(output.getvalue()), {
            "scenario": "round-trip", "status": "pending"})
        self.assertNotIn("private-request", output.getvalue())
        self.assertNotIn("private-event", output.getvalue())
        self.assertNotIn("private-worker", output.getvalue())
