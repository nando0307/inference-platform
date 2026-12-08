"""Short real-HTTP calibration run through the Python gateway and CPU workers."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-1.7B")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop_group(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
        process.communicate(timeout=2)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
        process.communicate(timeout=2)


class CapacityCalibrationGatewayCpuAcceptance(unittest.TestCase):
    def test_cli_calibrates_both_models_through_the_real_python_http_gateway(self):
        with tempfile.TemporaryDirectory(prefix="capacity-calibration-cpu-") as temp:
            root = Path(temp)
            os.chmod(root, 0o700)
            config = json.loads((ROOT / "configs/serving-a.json").read_text(encoding="utf-8"))
            worker_ports = set()
            for worker in config["workers"]:
                port = free_port()
                while port in worker_ports:
                    port = free_port()
                worker_ports.add(port)
                worker["endpoint"] = f"http://127.0.0.1:{port}"
            config_path = root / "serving.json"
            config_path.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
            gateway_port = free_port()
            while gateway_port in worker_ports:
                gateway_port = free_port()
            endpoint = f"http://127.0.0.1:{gateway_port}"
            env = os.environ.copy()
            env.update({
                "PYTHONPATH": str(ROOT),
                "ROUTING_BACKEND": "python",
                "XDG_STATE_HOME": str(root / "state"),
                "INFERENCE_API_TOKEN": "cpu-public-token",
                "WORKER_SMALL_0_TOKEN": "cpu-small-token",
                "WORKER_LARGE_1_TOKEN": "cpu-large-token",
            })
            gateway_log_path = root / "gateway.log"
            gateway_log = gateway_log_path.open("w+", encoding="utf-8")
            os.chmod(gateway_log_path, 0o600)
            gateway = subprocess.Popen(
                [sys.executable, str(ROOT / "tests/gateway_comparison_python_fixture.py"),
                 str(config_path), str(gateway_port)],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=gateway_log, stderr=subprocess.STDOUT, text=True,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    if gateway.poll() is not None:
                        gateway_log.flush()
                        self.fail("Python gateway fixture exited before readiness: "
                                  + gateway_log_path.read_text(encoding="utf-8")[-4000:])
                    try:
                        with urlopen(endpoint + "/ready", timeout=0.3) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(0.05)
                else:
                    gateway_log.flush()
                    self.fail("Python gateway fixture did not become ready: "
                              + gateway_log_path.read_text(encoding="utf-8")[-4000:])

                for index, model in enumerate(MODELS):
                    output = root / f"model-{index}.json"
                    result = subprocess.run(
                        [sys.executable, "-m", "benchmarks.capacity_calibration",
                         "--url", endpoint, "--config", str(config_path), "--model", model,
                         "--rate", "2", "--duration", "1.5", "--max-tokens", "2",
                         "--max-inflight", "2", "--max-pending", "4", "--warmups", "1",
                         "--run-timeout", "20", "--timeout", "8", "--slo-ms", "10000",
                         "--prompt", "fixture calibration", "--output", str(output)],
                        cwd=ROOT, env=env, text=True, capture_output=True,
                        timeout=25, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    evidence = json.loads(output.read_text(encoding="utf-8"))
                    self.assertTrue(evidence["complete"])
                    self.assertTrue(evidence["calibration_passed"])
                    self.assertEqual(len(evidence["warmups"]), 1)
                    self.assertEqual(len(evidence["steps"]), 1)
                    summary = evidence["steps"][0]["summary"]
                    self.assertEqual(summary["scheduled"], 3)
                    self.assertEqual(summary["submitted"], 3)
                    self.assertEqual(summary["completed"], 3)
                    self.assertEqual(summary["failed"], 0)
                    self.assertEqual(summary["rejected"], 0)
                    self.assertEqual(summary["generator_dropped"], 0)
                    self.assertEqual(len({row["response_id"] for row in evidence["steps"][0]["rows"]}), 3)
                    self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            finally:
                stop_group(gateway)
                gateway_log.close()


if __name__ == "__main__":
    unittest.main()
