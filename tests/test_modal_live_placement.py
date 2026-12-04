import importlib.util
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class ModalLivePlacementTests(unittest.TestCase):
    def test_timeout_stops_child_even_when_checkpoint_fails(self):
        modal = types.ModuleType("modal")
        modal.App = lambda _name: types.SimpleNamespace(
            function=lambda **_kwargs: lambda function: function,
            local_entrypoint=lambda: lambda function: function)
        static = types.ModuleType("modal_two_gpu_validation")
        static.image = static.cache_volume = static.result_volume = object()
        static.PROJECT_ROOT = ROOT
        static._prepare_cache = lambda: {}
        static._check_gateway_imports = lambda: None
        static._gpu_snapshot = lambda: ([], {})
        static.render_config = lambda *_args: (None, "digest")
        static._record_failure = lambda summary, error: summary.update(status="incomplete")
        checkpoints = 0

        def checkpoint(*_args):
            nonlocal checkpoints
            checkpoints += 1
            if checkpoints == 2:
                raise OSError("evidence volume full")

        static._checkpoint = checkpoint
        process = types.SimpleNamespace(pid=123, wait=Mock(side_effect=subprocess.TimeoutExpired("wait", 1)))
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "modal": modal, "modal_two_gpu_validation": static}), patch(
                "src.vllm_engine.stop_process_group") as stop, patch("subprocess.Popen", return_value=process):
            static.RUN_ROOT = Path(directory)
            spec = importlib.util.spec_from_file_location("modal_live_placement_test", ROOT / "modal_live_placement.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result = module.validate("round-trip", "commit", "source")
        stop.assert_called_once_with(process)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(checkpoints, 3)
