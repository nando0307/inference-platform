"""CPU-only tests for the approval gate and pinned Modal resource definition."""

import importlib.util
from pathlib import Path
import sys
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
