import builtins
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import sys
import types
import unittest
from unittest.mock import Mock, patch


def load_runner():
    modal = types.ModuleType("modal")

    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def __getattr__(self, name):
            return lambda *args, **kwargs: self

    modal.Image = Image
    modal.App = lambda name: types.SimpleNamespace(
        local_entrypoint=lambda: lambda function: function,
    )
    modal.Sandbox = types.SimpleNamespace(create=Mock())
    modal.Volume = types.SimpleNamespace(
        from_name=lambda *args, **kwargs: types.SimpleNamespace(commit=lambda: None))
    saved = sys.modules.get("modal")
    sys.modules["modal"] = modal
    try:
        path = Path(__file__).parents[1] / "modal_gateway_benchmark.py"
        spec = importlib.util.spec_from_file_location("modal_gateway_benchmark_tests", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if saved is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved


runner = load_runner()


class ModalGatewayBenchmarkTests(unittest.TestCase):
    uuids = ("GPU-00000000-0000-0000-0000-000000000001",
             "GPU-00000000-0000-0000-0000-000000000002")

    def _torch(self, property_uuids):
        properties = [types.SimpleNamespace(uuid=value) for value in property_uuids]
        cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda ordinal: "Tesla T4",
            get_device_properties=lambda ordinal: properties[ordinal],
        )
        return types.SimpleNamespace(cuda=cuda)

    def test_gpu_uuid_inventory_is_mapped_to_cuda_ordinals(self):
        inventory = (f"0, {self.uuids[1]}, Tesla T4\n"
                     f"1, {self.uuids[0]}, Tesla T4\n")
        with patch.dict("sys.modules", {"torch": self._torch([self.uuids[0], self.uuids[1]])}), \
                patch.object(runner.subprocess, "run", return_value=types.SimpleNamespace(stdout=inventory)):
            devices = runner._gpu_devices()
        self.assertEqual([row["uuid"] for row in devices], list(self.uuids))
        self.assertEqual([row["cuda_ordinal"] for row in devices], [0, 1])

    def test_gpu_mapping_rejects_conflicting_pytorch_identity(self):
        inventory = (f"0, {self.uuids[0]}, Tesla T4\n"
                     f"1, {self.uuids[1]}, Tesla T4\n")
        conflict = "GPU-00000000-0000-0000-0000-000000000003"
        with patch.dict("sys.modules", {"torch": self._torch([conflict, self.uuids[1]])}), \
                patch.object(runner.subprocess, "run", return_value=types.SimpleNamespace(stdout=inventory)):
            with self.assertRaisesRegex(RuntimeError, "map to the observed"):
                runner._gpu_devices()

    def test_config_uses_observed_uuid_order_and_exact_byte_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path, digest = runner._render_config(directory, [
                {"cuda_ordinal": 0, "uuid": self.uuids[1], "name": "Tesla T4"},
                {"cuda_ordinal": 1, "uuid": self.uuids[0], "name": "Tesla T4"},
            ])
            raw = path.read_bytes()
            config = json.loads(raw)
            self.assertEqual(config["hosts"]["local"]["gpu_uuids"], list(self.uuids[::-1]))
            self.assertEqual([worker["gpu_uuid"] for worker in config["workers"]],
                             list(self.uuids[::-1]))
            self.assertEqual(digest, runner.hashlib.sha256(raw).hexdigest())
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_direct_admission_rejects_wrong_and_whitespace_approval_without_gpu(self):
        with patch.object(runner.modal.Sandbox, "create") as create:
            for approval in ("no", " RUN-T4-COMPARISON", "RUN-T4-COMPARISON "):
                with self.subTest(approval=approval), self.assertRaisesRegex(ValueError, "not approved"):
                    runner.benchmark("commit", approval)
            create.assert_not_called()

    def test_local_prompt_rejects_wrong_and_whitespace_approval_without_gpu(self):
        with patch.object(runner.modal.Sandbox, "create") as create:
            for approval in ("no", " RUN-T4-COMPARISON", "RUN-T4-COMPARISON "):
                with self.subTest(approval=approval), patch.object(builtins, "input", return_value=approval):
                    with self.assertRaisesRegex(SystemExit, "not started"):
                        runner.main()
            create.assert_not_called()

    def test_exact_approval_creates_one_gpu_sandbox_and_returns_status(self):
        sandbox = Mock()
        sandbox.stdout.read.return_value = '{"run_id":"example","status":"completed"}'
        sandbox.poll.return_value = 0
        with patch.object(runner.modal.Sandbox, "create", return_value=sandbox) as create:
            result = runner.benchmark("commit", "RUN-T4-COMPARISON")
        self.assertEqual(result, {"run_id": "example", "status": "completed"})
        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.args[-1], "commit")
        self.assertEqual(create.call_args.kwargs["gpu"], "T4:2")
        sandbox.wait.assert_called_once_with()
        sandbox.poll.assert_called_once_with()
        sandbox.terminate.assert_called_once_with()

    def test_local_approval_passes_exact_phrase_to_admission(self):
        with patch.object(builtins, "input", return_value="RUN-T4-COMPARISON"), \
                patch.object(runner.subprocess, "check_output", side_effect=["", "commit\n"]), \
                patch.object(runner, "benchmark", return_value={"status": "completed"}) as admit:
            runner.main()
        admit.assert_called_once_with("commit", "RUN-T4-COMPARISON")

    def test_dirty_checkout_exits_before_calling_modal(self):
        with patch.object(runner.modal.Sandbox, "create") as create, \
                patch.object(builtins, "input", return_value="RUN-T4-COMPARISON"), \
                patch.object(runner.subprocess, "check_output", return_value=" M tracked.py\n"):
            with self.assertRaisesRegex(SystemExit, "dirty source tree"):
                runner.main()
            create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
