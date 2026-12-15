"""Short actual-HTTP CPU comparison of both gateway stacks."""

import json
import hashlib
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.metadata import version
from pathlib import Path

from benchmarks.workload_generator.config import validate_scenario
from benchmarks.workload_generator.trace import generate_trace, metadata, write_trace
from benchmarks.workload_generator.prompts import PromptProvider

ROOT = Path(__file__).resolve().parents[1]
SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE = "Qwen/Qwen3-1.7B"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop_group(process, *, input_line=None, timeout=20):
    if process is None or process.poll() is not None:
        return
    if input_line is not None:
        try:
            process.stdin.write(input_line + "\n")
            process.stdin.flush()
            process.wait(timeout=timeout)
            process.communicate(timeout=2)
            return
        except (BrokenPipeError, subprocess.TimeoutExpired):
            pass
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=timeout)
        process.communicate(timeout=2)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
        process.communicate(timeout=2)


class GatewayCpuComparisonAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--manifest-path",
                str(ROOT / "rust-gateway/Cargo.toml"),
                "--bin",
                "rust-gateway",
            ],
            cwd=ROOT,
            check=True,
            timeout=600,
        )
        metadata_result = json.loads(
            subprocess.check_output(
                [
                    "cargo",
                    "metadata",
                    "--no-deps",
                    "--format-version",
                    "1",
                    "--manifest-path",
                    str(ROOT / "rust-gateway/Cargo.toml"),
                ],
                cwd=ROOT,
                text=True,
            )
        )
        cls.rust_binary = (
            Path(metadata_result["target_directory"]) / "release" / "rust-gateway"
        )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gateway-cpu-comparison-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        os.chmod(self.root, 0o700)
        self.marker = self.root / "worker-posts.jsonl"
        config = json.loads((ROOT / "configs/serving-a.json").read_text())
        for worker in config["workers"]:
            worker["endpoint"] = f"http://127.0.0.1:{free_port()}"
        self.config_path = self.root / "serving.json"
        self.config_path.write_text(json.dumps(config, separators=(",", ":")) + "\n")
        self.base_env = os.environ.copy()
        self.base_env.update(
            {
                "PYTHONPATH": str(ROOT),
                "ROUTING_BACKEND": "python",
                "XDG_STATE_HOME": str(self.root / "state"),
                "INFERENCE_API_TOKEN": "cpu-fixture-public-token",
                "WORKER_SMALL_0_TOKEN": "cpu-small-token",
                "WORKER_LARGE_1_TOKEN": "cpu-large-token",
                "GATEWAY_CONTROL_WORKER_MARKER": str(self.marker),
            }
        )
        self.trace_path = self._make_trace()
        self.runtime_manifests = {
            "python": self.root / "python-runtime.json",
            "rust": self.root / "rust-runtime.json",
        }
        worker_runtime = {
            "fixture": "controlled-cpu-http-worker-v1",
            "python": sys.version.split()[0],
            "torch": None,
            "vllm": None,
        }
        rust_binary_hash = hashlib.sha256(self.rust_binary.read_bytes()).hexdigest()
        for side, gateway_runtime in (
            (
                "python",
                {
                    "python": sys.version.split()[0],
                    "fastapi": version("fastapi"),
                    "uvicorn": version("uvicorn"),
                },
            ),
            (
                "rust",
                {
                    "rustc": subprocess.check_output(
                        ["rustc", "--version"], text=True
                    ).strip(),
                    "release_binary_sha256": rust_binary_hash,
                },
            ),
        ):
            self.runtime_manifests[side].write_text(
                json.dumps(
                    {
                        "worker": worker_runtime,
                        "hardware": {"kind": "cpu-fixture", "devices": []},
                        "gateway": {side: gateway_runtime},
                    },
                    sort_keys=True,
                )
            )
        self.outputs = {"python": [], "rust": []}
        self.assertEqual(self.trace_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(
            self.trace_path.with_suffix(".meta.json").stat().st_mode & 0o777, 0o600
        )

    def _make_trace(self):
        scenario = validate_scenario(
            {
                "schema_version": 1,
                "id": "gateway_cpu_fixture",
                "duration_s": 10,
                "seed": 42,
                "arrival_process": "constant",
                "prompt_corpus_id": "synthetic-v1",
                "request_timeout_s": 180,
                "max_inflight": 8,
                "max_connections": 8,
                "phases": [
                    {
                        "id": "active",
                        "start_s": 0,
                        "end_s": 9,
                        "rate_rps": 1,
                        "model_probabilities": {SMALL: 0.5, LARGE: 0.5},
                        "arrival_process": "constant",
                        "input_profile": "short",
                        "output_profile": "short",
                        "stream_probability": 0.5,
                        "cancellation_probability": 0,
                    },
                    {
                        "id": "drain",
                        "start_s": 9,
                        "end_s": 10,
                        "rate_rps": 0,
                        "model_probabilities": {SMALL: 0.5, LARGE: 0.5},
                        "arrival_process": "constant",
                        "input_profile": "short",
                        "output_profile": "short",
                        "stream_probability": 0,
                        "cancellation_probability": 0,
                    },
                ],
            }
        )
        rows = generate_trace(scenario, prompt_provider=PromptProvider())
        self.assertEqual(len(rows), 8)
        for index, row in enumerate(rows):
            row["model"] = SMALL if index % 2 == 0 else LARGE
            row["model_revision"] = (
                "7ae557604adf67be50417f59c2c2f167def9a775"
                if row["model"] == SMALL
                else "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
            )
            row["stream"] = index % 2 == 1
            row["max_tokens"] = 2
            row["messages"] = [
                {
                    "role": "user",
                    "content": "FAIL_FOR_BENCHMARK"
                    if index == 7
                    else f"fixture request {index}",
                }
            ]
        # Keep the injected failing request in JSON while retaining exactly four JSON and four SSE samples.
        rows[6]["stream"], rows[7]["stream"] = True, False
        path = self.root / "gateway-cpu-trace.jsonl"
        write_trace(rows, metadata(scenario, rows), path)
        return path

    def _wait_ready(self, base, process, timeout=45):
        from urllib.request import urlopen

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stdout, stderr = process.communicate(timeout=2)
                self.fail(
                    f"Gateway fixture exited before readiness: {stderr or stdout}"
                )
            try:
                with urlopen(base + "/ready", timeout=0.3) as response:
                    if response.status == 200:
                        return
            except Exception:
                time.sleep(0.05)
        self.fail("Gateway fixture did not become ready.")

    def _start_python(self):
        port = free_port()
        worker_ports = {
            int(worker["endpoint"].rsplit(":", 1)[1])
            for worker in json.loads(self.config_path.read_text())["workers"]
        }
        while port in worker_ports:
            port = free_port()
        env = self.base_env.copy()
        env.pop("INFERENCE_CONTROL_SOCKET", None)
        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "tests/gateway_comparison_python_fixture.py"),
                str(self.config_path),
                str(port),
            ],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            self._wait_ready(f"http://127.0.0.1:{port}", process)
        except Exception:
            stop_group(process)
            raise
        return process, f"http://127.0.0.1:{port}"

    def _start_rust(self):
        port = free_port()
        worker_ports = {
            int(worker["endpoint"].rsplit(":", 1)[1])
            for worker in json.loads(self.config_path.read_text())["workers"]
        }
        while port in worker_ports:
            port = free_port()
        socket_path = self.root / "control.sock"
        ready = Path(str(socket_path) + ".ready")
        ready.unlink(missing_ok=True)
        socket_path.unlink(missing_ok=True)
        env = self.base_env.copy()
        env.update(
            {
                "GATEWAY_COMPARISON_DELAY_MS": "100",
                "GATEWAY_COMPARISON_INJECT_FAILURE": "1",
            }
        )
        service = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "tests/gateway_control_service_fixture.py"),
                str(self.config_path),
                str(socket_path),
            ],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30
        while (
            not ready.exists()
            and service.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        if not ready.exists():
            stdout, stderr = (
                service.communicate(timeout=2)
                if service.poll() is not None
                else ("", "")
            )
            stop_group(service, input_line="stop", timeout=5)
            self.fail(
                f"Python lifecycle fixture did not become ready: {stderr or stdout}"
            )
        socket_info = socket_path.lstat()
        parent_info = socket_path.parent.stat()
        self.assertEqual(
            socket_info.st_mode & 0o777,
            0o600,
            f"control socket mode={socket_info.st_mode & 0o777:o}",
        )
        self.assertEqual(
            parent_info.st_mode & 0o077,
            0,
            f"control socket parent mode={parent_info.st_mode & 0o777:o}",
        )
        gateway = subprocess.Popen(
            [
                str(self.rust_binary),
                "--config",
                str(self.config_path),
                "--control-socket",
                str(socket_path),
                "--bind",
                f"127.0.0.1:{port}",
            ],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            self._wait_ready(f"http://127.0.0.1:{port}", gateway)
        except Exception:
            stop_group(gateway)
            stop_group(service, input_line="stop", timeout=30)
            raise
        return service, gateway, f"http://127.0.0.1:{port}"

    def _replay(self, side, pair, endpoint):
        output = self.root / f"{side}-pair-{pair}.jsonl"
        command = [
            sys.executable,
            "-m",
            "benchmarks.workload_generator",
            "replay",
            "--trace",
            str(self.trace_path),
            "--endpoint",
            endpoint,
            "--output",
            str(output),
            "--max-inflight",
            "8",
            "--max-connections",
            "8",
            "--time-scale",
            "100",
            "--drain-timeout",
            "3",
            "--implementation",
            side,
            "--pair-number",
            str(pair),
            "--config",
            str(self.config_path),
            "--server-runtime-manifest",
            str(self.runtime_manifests[side]),
        ]
        if side == "rust":
            command.extend(["--rust-binary", str(self.rust_binary)])
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=self.base_env,
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, f"Replay failed: {result.stderr}")
        self.outputs[side].append(output)
        self.assertEqual(output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(output.with_suffix(".run.json").stat().st_mode & 0o777, 0o600)
        self.assertEqual(
            output.with_suffix(".summary.json").stat().st_mode & 0o777, 0o600
        )
        return json.loads(result.stdout.splitlines()[-1])

    def test_three_pairs_exercise_real_http_paths_and_detect_injected_delay_and_failure(
        self,
    ):
        order = (
            ("python", 1),
            ("rust", 1),
            ("rust", 2),
            ("python", 2),
            ("python", 3),
            ("rust", 3),
        )
        for side, pair in order:
            if side == "python":
                process, endpoint = self._start_python()
                try:
                    self._replay(side, pair, endpoint)
                finally:
                    stop_group(process)
            else:
                service, gateway, endpoint = self._start_rust()
                try:
                    self._replay(side, pair, endpoint)
                finally:
                    stop_group(gateway)
                    stop_group(service, input_line="stop", timeout=30)
        report_path = self.root / "cpu-comparison.json"
        compared = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.workload_generator.gateway_compare",
                "--trace",
                str(self.trace_path),
                "--python",
                *map(str, self.outputs["python"]),
                "--rust",
                *map(str, self.outputs["rust"]),
                "--output",
                str(report_path),
            ],
            cwd=ROOT,
            env=self.base_env,
            text=True,
            capture_output=True,
            check=False,
            timeout=20,
        )
        self.assertEqual(
            compared.returncode,
            0,
            f"stdout={compared.stdout}\nstderr={compared.stderr}",
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        self.assertEqual(report["trace"]["request_count"], 8)
        json_latency_deltas = []
        for pair in report["pairs"]:
            all_requests = next(
                group
                for group in pair["groups"]
                if group["phase_id"] == "all" and group["traffic"] == "all"
            )
            self.assertEqual(all_requests["python"]["outcomes"]["success"], 8)
            self.assertEqual(all_requests["rust"]["outcomes"]["error"], 1)
            json_requests = next(
                group
                for group in pair["groups"]
                if group["phase_id"] == "active" and group["traffic"] == "json"
            )
            json_latency_deltas.append(
                json_requests["rust_minus_python"]["completion_latency_ms"]["p50"]
            )
        self.assertGreater(sum(json_latency_deltas) / len(json_latency_deltas), 50)
        self.assertEqual(report_path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
