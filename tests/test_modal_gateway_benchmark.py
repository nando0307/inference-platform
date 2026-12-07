import builtins
import importlib.util
import json
import os
import signal
import socket
import subprocess
import time
from urllib.request import urlopen
from pathlib import Path
import tempfile
import sys
import types
import unittest
from unittest.mock import Mock, patch


def load_runner():
    modal = types.ModuleType("modal")
    image_calls = []

    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def __getattr__(self, name):
            def call(*args, **kwargs):
                image_calls.append((name, kwargs))
                return self

            return call

    modal.Image = Image
    modal.App = lambda name: types.SimpleNamespace(
        local_entrypoint=lambda: lambda function: function,
    )
    modal.Sandbox = types.SimpleNamespace(create=Mock())
    modal.Volume = types.SimpleNamespace(
        from_name=lambda *args, **kwargs: types.SimpleNamespace(commit=lambda: None)
    )
    modal.image_calls = image_calls
    saved = sys.modules.get("modal")
    sys.modules["modal"] = modal
    try:
        path = Path(__file__).parents[1] / "modal_gateway_benchmark.py"
        spec = importlib.util.spec_from_file_location(
            "modal_gateway_benchmark_tests", path
        )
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
    uuids = (
        "GPU-00000000-0000-0000-0000-000000000001",
        "GPU-00000000-0000-0000-0000-000000000002",
    )

    def _torch(self, property_uuids):
        properties = [types.SimpleNamespace(uuid=value) for value in property_uuids]
        cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda ordinal: "Tesla T4",
            get_device_properties=lambda ordinal: properties[ordinal],
        )
        return types.SimpleNamespace(cuda=cuda)

    def test_local_image_sources_follow_all_build_steps(self):
        calls = runner.modal.image_calls
        source_indices = [
            index
            for index, (name, _) in enumerate(calls)
            if name in {"add_local_dir", "add_local_python_source", "add_local_file"}
        ]
        self.assertTrue(source_indices)
        self.assertEqual(
            [calls[index][0] for index in source_indices],
            ["add_local_dir", "add_local_python_source"],
        )
        self.assertTrue(
            all(calls[index][1].get("copy") is True for index in source_indices)
        )
        self.assertGreater(
            max(
                index
                for index, (name, _) in enumerate(calls)
                if name in {"uv_pip_install", "apt_install", "run_commands"}
            ),
            max(source_indices),
        )

    def test_source_filter_accepts_modal_relative_paths_and_keeps_rust_sources(self):
        self.assertFalse(runner._ignore_source_path(Path("rust-gateway/Cargo.toml")))
        self.assertFalse(runner._ignore_source_path(Path("rust-gateway/src/main.rs")))
        self.assertFalse(
            runner._ignore_source_path(Path("src/live_placement_adapter.py"))
        )
        self.assertTrue(
            runner._ignore_source_path(Path("rust-gateway/target/release/rust-gateway"))
        )
        self.assertTrue(runner._ignore_source_path(Path("../outside/Cargo.toml")))
        self.assertTrue(runner._ignore_source_path(Path("/tmp/outside/Cargo.toml")))

    def test_gpu_uuid_inventory_is_mapped_to_cuda_ordinals(self):
        inventory = f"0, {self.uuids[1]}, Tesla T4\n1, {self.uuids[0]}, Tesla T4\n"
        with (
            patch.dict(
                "sys.modules", {"torch": self._torch([self.uuids[0], self.uuids[1]])}
            ),
            patch.object(
                runner.subprocess,
                "run",
                return_value=types.SimpleNamespace(stdout=inventory),
            ),
        ):
            devices = runner._gpu_devices()
        self.assertEqual([row["uuid"] for row in devices], list(self.uuids))
        self.assertEqual([row["cuda_ordinal"] for row in devices], [0, 1])

    def test_gpu_mapping_rejects_conflicting_pytorch_identity(self):
        inventory = f"0, {self.uuids[0]}, Tesla T4\n1, {self.uuids[1]}, Tesla T4\n"
        conflict = "GPU-00000000-0000-0000-0000-000000000003"
        with (
            patch.dict(
                "sys.modules", {"torch": self._torch([conflict, self.uuids[1]])}
            ),
            patch.object(
                runner.subprocess,
                "run",
                return_value=types.SimpleNamespace(stdout=inventory),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "map to the observed"):
                runner._gpu_devices()

    def test_config_uses_observed_uuid_order_and_exact_byte_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path, digest = runner._render_config(
                directory,
                [
                    {"cuda_ordinal": 0, "uuid": self.uuids[1], "name": "Tesla T4"},
                    {"cuda_ordinal": 1, "uuid": self.uuids[0], "name": "Tesla T4"},
                ],
            )
            raw = path.read_bytes()
            config = json.loads(raw)
            self.assertEqual(
                config["hosts"]["local"]["gpu_uuids"], list(self.uuids[::-1])
            )
            self.assertEqual(
                [worker["gpu_uuid"] for worker in config["workers"]],
                list(self.uuids[::-1]),
            )
            self.assertEqual(digest, runner.hashlib.sha256(raw).hexdigest())
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_rust_readiness_uses_reported_fields_and_owner_checks_revision(self):
        expected = {
            "worker": {
                "model": "model-a",
                "revision": "rev-1",
                "gpu_uuid": self.uuids[0],
            }
        }
        worker = {"state": "ready", "model": "model-a", "gpu_uuid": self.uuids[0]}
        metrics = {"workers": {"worker": worker}}
        process = Mock()
        process.poll.return_value = None

        def response(url, token):
            if url.endswith("/health"):
                return 200, {"status": "alive"}
            if url.endswith("/ready"):
                return 200, {"status": "ready"}
            return 200, metrics

        with (
            patch.object(runner, "_request_json", side_effect=response),
            patch.object(runner.time, "sleep"),
        ):
            self.assertEqual(
                runner._wait_ready(
                    "http://127.0.0.1:8001",
                    "token",
                    process,
                    expected,
                    require_revision=False,
                ),
                metrics,
            )
            with self.assertRaises(TimeoutError):
                runner._wait_ready(
                    "http://127.0.0.1:8000", "token", process, expected, timeout=0.001
                )
            metrics["workers"]["worker"]["gpu_uuid"] = self.uuids[1]
            with self.assertRaises(TimeoutError):
                runner._wait_ready(
                    "http://127.0.0.1:8001",
                    "token",
                    process,
                    expected,
                    timeout=0.001,
                    require_revision=False,
                )

    def test_replay_supplies_release_binary_only_for_rust(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(runner, "_runtime_manifest", return_value={}),
            patch.object(runner, "_gpu_devices", return_value=[]),
        ):
            for implementation, pair in (
                ("python", 1),
                ("rust", 1),
                ("rust", 2),
                ("rust", 3),
            ):
                with self.subTest(implementation=implementation, pair=pair):
                    output, command = runner._run_replay(
                        implementation,
                        pair,
                        "trace",
                        "config",
                        directory,
                        "token",
                        "commit",
                    )
                    self.assertEqual(output.name, f"{implementation}-pair-{pair}.jsonl")
                    if implementation == "rust":
                        self.assertEqual(
                            command[command.index("--rust-binary") + 1],
                            str(runner.RUST_BINARY),
                        )
                    else:
                        self.assertNotIn("--rust-binary", command)

    def test_failed_startup_captures_owner_and_rust_shutdown_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "models": {"small": {"id": "model", "revision": "rev"}},
                        "workers": [
                            {
                                "id": "worker",
                                "model": "model",
                                "service_token_env": "WORKER_TOKEN",
                            }
                        ],
                    }
                )
            )
            owner, public = Mock(), Mock()

            def local_path(value):
                return Path(directory) if value == "/tmp" else Path(value)

            for implementation in ("python", "rust"):
                for failure in ("nonzero", "timeout"):
                    failing = "owner" if implementation == "python" else "public"
                    failed_process = owner if implementation == "python" else public

                    def stop(process, **kwargs):
                        if process is failed_process:
                            if failure == "timeout":
                                raise runner.subprocess.TimeoutExpired("gateway", 10)
                            return {"status": "stopped", "returncode": 1}
                        return {"status": "stopped", "returncode": 0}

                    with (
                        self.subTest(implementation=implementation, failure=failure),
                        patch.object(runner, "Path", side_effect=local_path),
                        patch.object(Path, "exists", return_value=True),
                        patch.object(
                            runner.subprocess, "Popen", side_effect=[owner, public]
                        ),
                        patch.object(
                            runner,
                            "_wait_ready",
                            side_effect=(
                                RuntimeError("unready")
                                if implementation == "python"
                                else [None, RuntimeError("unready")]
                            ),
                        ),
                        patch.object(
                            runner, "_clean_gpu_processes", return_value=True
                        ) as gpu_check,
                        patch.object(
                            runner, "_stop_process", side_effect=stop
                        ) as stop_call,
                    ):
                        with self.assertRaises(runner.StartupCleanupError) as caught:
                            runner._start_arm(implementation, config, "token")
                    self.assertEqual(
                        caught.exception.cleanup[failing].get("returncode"),
                        1 if failure == "nonzero" else None,
                    )
                    self.assertEqual(
                        caught.exception.cleanup[failing].get("error_type"),
                        "TimeoutExpired" if failure == "timeout" else None,
                    )
                    self.assertIn(
                        owner, [call.args[0] for call in stop_call.call_args_list]
                    )
                    if implementation == "rust":
                        self.assertIn(
                            public, [call.args[0] for call in stop_call.call_args_list]
                        )
                    gpu_check.assert_called_once_with()
                    self.assertTrue(caught.exception.cleanup["gpu_processes_clear"])

    def test_failed_startup_cleanup_is_persisted_for_both_gateways(self):
        for failing in ("owner", "public"):
            with (
                self.subTest(failing=failing),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                binary = root / "rust-gateway"
                binary.write_bytes(b"binary")
                cleanup = {
                    "status": "failed",
                    "gpu_processes_clear": True,
                    "owner": {"returncode": int(failing == "owner")},
                    "public": {"returncode": int(failing == "public")},
                }

                def generate(command, **kwargs):
                    trace = Path(command[command.index("--output") + 1])
                    trace.write_text("trace")
                    trace.with_suffix(".meta.json").write_text("{}")
                    return types.SimpleNamespace(returncode=0, stdout="")

                with (
                    patch.dict(
                        "sys.modules",
                        {
                            "modal_hf_cache": types.SimpleNamespace(
                                verify_manifest=lambda root: True
                            )
                        },
                    ),
                    patch.object(runner, "RESULT_ROOT", root),
                    patch.object(runner, "RUST_BINARY", binary),
                    patch.object(runner, "_gpu_devices", return_value=[]),
                    patch.object(
                        runner,
                        "_render_config",
                        return_value=(root / "config", "digest"),
                    ),
                    patch.object(
                        runner,
                        "_start_arm",
                        side_effect=runner.StartupCleanupError(cleanup),
                    ),
                    patch.object(runner, "_clean_gpu_processes", return_value=True),
                    patch.object(runner.subprocess, "run", side_effect=generate),
                ):
                    result = runner._run_comparison("commit")
                summary = json.loads(
                    (root / result["run_id"] / "summary-v1.json").read_text()
                )
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(summary["arms"][0]["cleanup"], cleanup)
                self.assertEqual(summary["cleanup"]["status"], "arm_cleanup_failed")
                self.assertEqual(len(summary["arms"]), 1)

    def test_real_uvicorn_owner_graceful_signal_shutdown(self):
        # A real CLI server re-raises its captured signal after its ASGI
        # lifespan finishes. Verify actual HTTP readiness and shutdown cleanup.
        for stop_signal in (signal.SIGTERM, signal.SIGINT):
            with (
                self.subTest(stop_signal=stop_signal),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                (root / "fixture.py").write_text(
                    "from pathlib import Path\n"
                    "async def app(scope, receive, send):\n"
                    "    if scope['type'] == 'lifespan':\n"
                    "        while True:\n"
                    "            event = await receive()\n"
                    "            if event['type'] == 'lifespan.startup':\n"
                    "                await send({'type':'lifespan.startup.complete'})\n"
                    "            else:\n"
                    "                Path('shutdown-complete').write_text('done')\n"
                    "                await send({'type':'lifespan.shutdown.complete'})\n"
                    "                return\n"
                    "    else:\n"
                    "        await send({'type':'http.response.start','status':200,'headers':[]})\n"
                    "        await send({'type':'http.response.body','body':b'ready'})\n"
                )
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "fixture:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--no-access-log",
                    ],
                    cwd=root,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                try:
                    deadline = time.monotonic() + 10
                    while True:
                        try:
                            with urlopen(
                                f"http://127.0.0.1:{port}/health", timeout=0.2
                            ) as response:
                                self.assertEqual(response.read(), b"ready")
                            break
                        except OSError:
                            if (
                                process.poll() is not None
                                or time.monotonic() >= deadline
                            ):
                                self.fail("Uvicorn fixture failed to become ready")
                            time.sleep(0.01)
                    with patch.object(
                        runner, "_clean_gpu_processes", return_value=True
                    ):
                        cleanup = runner._stop_arm(
                            {
                                "owner": process,
                                "public": None,
                                "socket_dir": root / "socket",
                            },
                            owner_sig=stop_signal,
                        )
                    self.assertEqual((root / "shutdown-complete").read_text(), "done")
                    self.assertEqual(cleanup["status"], "complete", cleanup)
                    if stop_signal == signal.SIGTERM:
                        self.assertEqual(process.returncode, -stop_signal)
                    else:
                        self.assertIn(process.returncode, (0, -stop_signal))
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)

    def test_signal_exit_is_accepted_only_for_requested_owner_stop_with_clear_gpu(self):
        stopped = {"status": "stopped", "returncode": -15, "requested_signal": 15}
        self.assertFalse(runner._cleanup_failed(None, stopped, True))
        self.assertTrue(runner._cleanup_failed(stopped, None, True))
        self.assertTrue(runner._cleanup_failed(None, stopped, False))
        for row in (
            {"status": "already_stopped", "returncode": -15, "requested_signal": 15},
            {"status": "stopped", "returncode": -15},
            {"status": "stopped", "returncode": -15, "requested_signal": 2},
            {"status": "forced", "returncode": -15, "requested_signal": 15},
            {"status": "stopped", "returncode": 1, "requested_signal": 15},
        ):
            with self.subTest(row=row):
                self.assertTrue(runner._cleanup_failed(None, row, True))

    def test_nonzero_rust_shutdown_is_failed_cleanup(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                runner,
                "_stop_process",
                side_effect=[
                    {"status": "stopped", "returncode": 1},
                    {"status": "stopped", "returncode": 0},
                ],
            ),
            patch.object(runner, "_clean_gpu_processes", return_value=True),
        ):
            cleanup = runner._stop_arm(
                {
                    "public": object(),
                    "owner": object(),
                    "socket_dir": Path(directory) / "socket",
                }
            )
            self.assertEqual(cleanup["status"], "failed")
            self.assertEqual(cleanup["public"]["returncode"], 1)

    def test_nonzero_python_owner_shutdown_is_failed_cleanup(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                runner,
                "_stop_process",
                return_value={"status": "stopped", "returncode": 1},
            ),
            patch.object(runner, "_clean_gpu_processes", return_value=True),
        ):
            cleanup = runner._stop_arm(
                {
                    "public": None,
                    "owner": object(),
                    "socket_dir": Path(directory) / "socket",
                }
            )
            self.assertEqual(cleanup["status"], "failed")
            self.assertEqual(cleanup["owner"]["returncode"], 1)

    def test_stop_timeout_still_attempts_other_process_and_gpu_check(self):
        for failing in ("public", "owner"):
            with (
                self.subTest(failing=failing),
                tempfile.TemporaryDirectory() as directory,
            ):
                public, owner = object(), object()

                def stop(process, **kwargs):
                    if process is (public if failing == "public" else owner):
                        raise runner.subprocess.TimeoutExpired("gateway", 10)
                    return {"status": "stopped", "returncode": 0}

                with (
                    patch.object(
                        runner, "_stop_process", side_effect=stop
                    ) as stop_call,
                    patch.object(
                        runner, "_clean_gpu_processes", return_value=True
                    ) as gpu_check,
                ):
                    cleanup = runner._stop_arm(
                        {
                            "public": public,
                            "owner": owner,
                            "socket_dir": Path(directory) / "socket",
                        }
                    )
                self.assertEqual(cleanup["status"], "failed")
                self.assertEqual(cleanup[failing]["error_type"], "TimeoutExpired")
                self.assertEqual(
                    cleanup["owner" if failing == "public" else "public"]["returncode"],
                    0,
                )
                self.assertEqual(
                    [call.args[0] for call in stop_call.call_args_list], [public, owner]
                )
                gpu_check.assert_called_once_with()

    def test_gpu_check_error_never_claims_clean_shutdown(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                runner,
                "_stop_process",
                return_value={"status": "stopped", "returncode": 0},
            ),
            patch.object(
                runner, "_clean_gpu_processes", side_effect=OSError("unavailable")
            ),
        ):
            cleanup = runner._stop_arm(
                {
                    "public": None,
                    "owner": object(),
                    "socket_dir": Path(directory) / "socket",
                }
            )
        self.assertEqual(cleanup["status"], "failed")
        self.assertEqual(cleanup["gpu_check_error_type"], "OSError")

    def test_sixth_arm_owner_failure_survives_successful_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "rust-gateway"
            binary.write_bytes(b"binary")
            config = root / "config.json"
            config.write_text("{}")

            def run(command, **kwargs):
                if "generate" in command:
                    trace = Path(command[command.index("--output") + 1])
                    trace.write_text("trace")
                    trace.with_suffix(".meta.json").write_text("{}")
                if "replay" in command:
                    output = Path(command[command.index("--output") + 1])
                    output.write_text("result")
                    output.with_suffix(".run.json").write_text('{"complete":true}')
                return types.SimpleNamespace(returncode=0, stdout="")

            def start_arm(implementation, config_path, token):
                start_arm.count += 1
                return {
                    "endpoint": "http://127.0.0.1:8000",
                    "owner": ("owner", start_arm.count),
                    "public": ("public", start_arm.count)
                    if implementation == "rust"
                    else None,
                    "socket_dir": root / "socket",
                }

            start_arm.count = 0

            def stop_process(process, **kwargs):
                return {"status": "stopped", "returncode": int(process == ("owner", 6))}

            with (
                patch.dict(
                    "sys.modules",
                    {
                        "modal_hf_cache": types.SimpleNamespace(
                            verify_manifest=lambda root: True
                        )
                    },
                ),
                patch.object(runner, "RESULT_ROOT", root),
                patch.object(runner, "RUST_BINARY", binary),
                patch.object(runner, "_gpu_devices", return_value=[]),
                patch.object(runner, "_render_config", return_value=(config, "digest")),
                patch.object(runner, "_start_arm", side_effect=start_arm),
                patch.object(runner, "_stop_process", side_effect=stop_process),
                patch.object(runner, "_runtime_manifest", return_value={}),
                patch.object(runner, "_clean_gpu_processes", return_value=True),
                patch.object(runner.subprocess, "run", side_effect=run),
                patch.object(runner.result_volume, "commit") as volume_commit,
            ):
                result = runner._run_comparison("commit")
                volume_commit.assert_not_called()
            self.assertEqual(result["status"], "incomplete")
            summary = json.loads(
                (root / result["run_id"] / "summary-v1.json").read_text()
            )
            self.assertEqual(len(summary["arms"]), 6)
            self.assertEqual(summary["arms"][-1]["cleanup"]["status"], "failed")
            self.assertEqual(summary["comparison"]["exit_code"], 0)
            self.assertEqual(summary["cleanup"]["status"], "arm_cleanup_failed")
            self.assertEqual(summary["status"], "incomplete")

    def test_direct_admission_rejects_wrong_and_whitespace_approval_without_gpu(self):
        with patch.object(runner.modal.Sandbox, "create") as create:
            for approval in ("no", " RUN-T4-COMPARISON", "RUN-T4-COMPARISON "):
                with (
                    self.subTest(approval=approval),
                    self.assertRaisesRegex(ValueError, "not approved"),
                ):
                    runner.benchmark("commit", approval)
            create.assert_not_called()

    def test_local_prompt_rejects_wrong_and_whitespace_approval_without_gpu(self):
        with patch.object(runner.modal.Sandbox, "create") as create:
            for approval in ("no", " RUN-T4-COMPARISON", "RUN-T4-COMPARISON "):
                with (
                    self.subTest(approval=approval),
                    patch.object(builtins, "input", return_value=approval),
                ):
                    with self.assertRaisesRegex(SystemExit, "not started"):
                        runner.main()
            create.assert_not_called()

    def test_launcher_awaits_shutdown_without_container_only_volume_api(self):
        # Modal's Sandbox filesystem contract commits mounted Volumes at
        # shutdown. Volume.commit itself is a container-only SDK operation.
        for exit_code in (0, 1):
            with self.subTest(exit_code=exit_code):
                sandbox = Mock()
                sandbox.stdout.read.return_value = (
                    '{"run_id":"example","status":"completed"}'
                )
                sandbox.poll.return_value = exit_code
                with (
                    patch.object(
                        runner.modal.Sandbox, "create", return_value=sandbox
                    ) as create,
                    patch.object(
                        runner.result_volume,
                        "commit",
                        side_effect=RuntimeError("Volume is not mounted locally"),
                    ) as commit,
                ):
                    if exit_code:
                        with self.assertRaisesRegex(RuntimeError, "Sandbox failed"):
                            runner.benchmark("commit", "RUN-T4-COMPARISON")
                    else:
                        result = runner.benchmark("commit", "RUN-T4-COMPARISON")
                        self.assertEqual(
                            result, {"run_id": "example", "status": "completed"}
                        )
                self.assertEqual(create.call_count, 1)
                self.assertEqual(create.call_args.args[-1], "commit")
                self.assertEqual(create.call_args.kwargs["gpu"], "T4:2")
                sandbox.wait.assert_called_once_with()
                sandbox.terminate.assert_called_once_with(wait=True)
                commit.assert_not_called()

    def test_stdout_failure_still_awaits_sandbox_shutdown(self):
        sandbox = Mock()
        sandbox.stdout.read.side_effect = OSError("transport lost")
        with (
            patch.object(runner.modal.Sandbox, "create", return_value=sandbox),
            patch.object(runner.result_volume, "commit") as commit,
        ):
            with self.assertRaisesRegex(OSError, "transport lost"):
                runner.benchmark("commit", "RUN-T4-COMPARISON")
        sandbox.terminate.assert_called_once_with(wait=True)
        commit.assert_not_called()

    def test_local_approval_passes_exact_phrase_to_admission(self):
        with (
            patch.object(builtins, "input", return_value="RUN-T4-COMPARISON"),
            patch.object(
                runner.subprocess, "check_output", side_effect=["", "commit\n"]
            ),
            patch.object(
                runner, "benchmark", return_value={"status": "completed"}
            ) as admit,
        ):
            runner.main()
        admit.assert_called_once_with("commit", "RUN-T4-COMPARISON")

    def test_dirty_checkout_exits_before_calling_modal(self):
        with (
            patch.object(runner.modal.Sandbox, "create") as create,
            patch.object(builtins, "input", return_value="RUN-T4-COMPARISON"),
            patch.object(
                runner.subprocess, "check_output", return_value=" M tracked.py\n"
            ),
        ):
            with self.assertRaisesRegex(SystemExit, "dirty source tree"):
                runner.main()
            create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
