"""CPU-only tests for the approval gate and pinned Modal resource definition."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    calls = []
    fake_modal = types.ModuleType("modal")

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **kwargs):
            calls.append(("function", kwargs))
            def decorate(function):
                function.remote = Mock(return_value={"run_id": "fixture", "status": "completed"})
                return function
            return decorate

        def local_entrypoint(self):
            return lambda function: function

    fake_modal.App = App
    fake_modal.Volume = types.SimpleNamespace(from_name=lambda *args, **kwargs: object())
    static = types.ModuleType("modal_two_gpu_validation")
    static.image = object()
    static.source_bundle_hash = lambda _root: "bundle-hash"
    static._prepare_cache = lambda: {"cache": "verified"}
    static._gpu_snapshot = Mock()
    static.render_config = Mock()
    saved_modal = sys.modules.get("modal")
    saved_static = sys.modules.get("modal_two_gpu_validation")
    sys.modules["modal"] = fake_modal
    sys.modules["modal_two_gpu_validation"] = static
    try:
        path = ROOT / "modal_adaptive_placement.py"
        spec = importlib.util.spec_from_file_location("modal_adaptive_placement_tests", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._test_calls = calls
        return module
    finally:
        if saved_modal is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved_modal
        if saved_static is None:
            sys.modules.pop("modal_two_gpu_validation", None)
        else:
            sys.modules["modal_two_gpu_validation"] = saved_static


class ModalAdaptivePlacementTests(unittest.TestCase):
    def setUp(self):
        self.runner = load_runner()

    def test_definition_is_single_container_two_t4_zero_retries(self):
        functions = [kwargs for name, kwargs in self.runner._test_calls if name == "function"]
        self.assertEqual(len(functions), 2)
        run = next(row for row in functions if row.get("gpu"))
        self.assertEqual(run["gpu"], "T4:2")
        self.assertEqual(run["cpu"], 4)
        self.assertEqual(run["memory"], 8192)
        self.assertEqual(run["max_containers"], 1)
        self.assertEqual(run["retries"], 0)
        self.assertEqual(run["timeout"], 21600)

    def test_preflight_checks_scenario_and_cache_without_gpu_call(self):
        with patch("builtins.print"), patch.object(self.runner.verify_offline_cache, "remote",
                                                    return_value={"cache": "verified"}) as cache:
            self.runner.main(preflight=True)
        cache.assert_called_once_with()
        self.runner.static._gpu_snapshot.assert_not_called()
        self.runner.run_comparison.remote.assert_not_called()

    def test_remote_source_precedes_a_conflicting_installed_benchmarks_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            shadow_package = Path(temporary) / "benchmarks"
            shadow_package.mkdir()
            (shadow_package / "__init__.py").write_text("shadow = True\n", encoding="utf-8")
            real_source = ROOT.resolve()
            saved_modules = {name: module for name, module in sys.modules.items()
                             if name == "benchmarks" or name.startswith("benchmarks.")}
            with patch.object(self.runner.sys, "path", [temporary, *sys.path]), \
                    patch.dict(os.environ, PYTHONPATH=temporary):
                try:
                    for name in list(saved_modules):
                        sys.modules.pop(name)
                    self.runner._ensure_project_source_first(real_source)
                    import benchmarks.workload_generator.prompts as prompts
                    self.assertEqual(Path(prompts.__file__).resolve(),
                                     real_source / "benchmarks/workload_generator/prompts.py")
                finally:
                    for name in list(sys.modules):
                        if name == "benchmarks" or name.startswith("benchmarks."):
                            sys.modules.pop(name)
                    sys.modules.update(saved_modules)

    def test_gpu_cleanup_observation_fails_closed(self):
        with patch.object(self.runner.subprocess, "run", return_value=types.SimpleNamespace(
                stdout="987, GPU-fixture\n")):
            self.assertEqual(self.runner._gpu_compute_processes(), {
                "status": "available", "processes": [{"pid": 987, "gpu_uuid": "GPU-fixture"}]})
        with patch.object(self.runner.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(self.runner._gpu_compute_processes()["status"], "unavailable")
        with patch.object(self.runner.subprocess, "run", return_value=types.SimpleNamespace(stdout="")):
            self.assertEqual(self.runner._gpu_compute_processes(), {"status": "available", "processes": []})

    def test_nonempty_gpu_processes_stop_before_next_arm(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            root = Path(temporary)
            scenario = types.SimpleNamespace(prompt_corpus_id="fixture")
            trace_meta = {"models": {"small": {"revision": "pinned"}}, "trace_id": "fixture"}
            config = types.SimpleNamespace(policy="least-inflight")
            self.runner.static._gpu_snapshot.return_value = (
                [{"name": "Tesla T4"}, {"name": "Tesla T4"}], {})
            def render_config(source, target, devices):
                target.write_text("fixture")
                return config, "digest"
            self.runner.static.render_config.side_effect = render_config
            self.runner.RESULT_VOLUME = types.SimpleNamespace(commit=Mock())
            workload_config = types.ModuleType("benchmarks.workload_generator.config")
            workload_config.load_scenario = lambda _: scenario
            prompts = types.ModuleType("benchmarks.workload_generator.prompts")
            prompts.PromptProvider = lambda **_: object()
            prompts.load_tokenizers = lambda: {}
            trace = types.ModuleType("benchmarks.workload_generator.trace")
            trace.generate_trace = lambda *args, **kwargs: []
            trace.metadata = lambda *args: trace_meta
            def write_trace(records, meta, path):
                path.write_text("")
                path.with_suffix(".meta.json").write_text(json.dumps(meta))
            trace.write_trace = write_trace
            compare = types.ModuleType("benchmarks.workload_generator.placement_compare")
            compare.compare_runs = Mock()
            cache = types.ModuleType("modal_hf_cache")
            cache.MODELS = {"small": "pinned"}
            def run_command(command, **kwargs):
                arm_dir = root / Path(command[command.index("--output") + 1]).relative_to(root)
                arm_dir.mkdir()
                (arm_dir / "results.run.json").write_text(json.dumps({
                    "complete": True, "cleanup_proven": True}))
                return types.SimpleNamespace(returncode=0)
            modules = {"benchmarks.workload_generator.config": workload_config,
                       "benchmarks.workload_generator.prompts": prompts,
                       "benchmarks.workload_generator.trace": trace,
                       "benchmarks.workload_generator.placement_compare": compare,
                       "modal_hf_cache": cache}
            with patch.dict(sys.modules, modules), patch.object(self.runner, "RUN_ROOT", root), \
                 patch.object(self.runner, "_ensure_project_source_first"), \
                 patch.object(self.runner.subprocess, "run", side_effect=run_command) as invoked, \
                 patch.object(self.runner, "_gpu_compute_processes", return_value={
                     "status": "available", "processes": [{"pid": 987, "gpu_uuid": "GPU-fixture"}]}):
                result = self.runner.run_comparison("commit", "bundle")
                self.assertEqual(invoked.call_count, 1)
                self.runner.RESULT_VOLUME.commit.side_effect = OSError("volume commit failed")
                with self.assertRaises(OSError):
                    self.runner.run_comparison("commit", "bundle")
            self.assertEqual(invoked.call_count, 2)
            self.assertEqual(result["arms_completed"], 0)
            self.assertEqual(result["status"], "incomplete")
            summary = json.loads((root / result["run_id"] / "summary-v1.json").read_text())
            self.assertEqual(summary["evidence_commit"], "committed")
            failed_path = next(path for path in root.glob("*/summary-v1.json")
                               if path.parent.name != result["run_id"])
            self.assertEqual(json.loads(failed_path.read_text())["evidence_commit"], "failed")
            self.assertEqual(summary["sequence"][0]["gpu_cleanup_observation"]["processes"][0]["pid"], 987)
            self.assertEqual(summary["incomplete_reason"], "gpu_cleanup_unproven")
            compare.compare_runs.assert_not_called()

    def test_wrong_approval_never_invokes_gpu_function(self):
        with patch("subprocess.check_output", side_effect=["", "source-commit"]), \
             patch("builtins.input", return_value="NO"), patch("builtins.print"):
            with self.assertRaises(SystemExit):
                self.runner.main(approved_cost="reviewed estimate")
        self.runner.run_comparison.remote.assert_not_called()

    def test_exact_approval_calls_one_comparison_run(self):
        with patch("subprocess.check_output", side_effect=["", "source-commit"]), \
             patch("builtins.input", return_value="RUN-ADAPTIVE-DB"), patch("builtins.print"):
            self.runner.main(approved_cost="reviewed estimate")
        self.runner.run_comparison.remote.assert_called_once_with("source-commit", "bundle-hash")


if __name__ == "__main__":
    unittest.main()
