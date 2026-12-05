"""Cross-process Rust admission through Python lifecycle to a local HTTP worker."""
import hashlib
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "rust-control-plane"
SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class GatewayControlSubprocessAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["cargo", "build", "--locked", "--manifest-path", str(RUST / "Cargo.toml"),
                        "--bin", "control_acceptance"], cwd=ROOT, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        cls.client = RUST / "target/debug/control_acceptance"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gateway-control-e2e-")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.marker = root / "worker-requests.log"
        placement = "serving-b.json" if self._testMethodName == "test_mismatched_replica_is_rejected_before_pin" else "serving-d.json"
        raw = json.loads((ROOT / "configs" / placement).read_text())
        for worker in raw["workers"]:
            worker["endpoint"] = f"http://127.0.0.1:{free_port()}"
            if worker["id"] == "small-0":
                worker["service_token_env"] = "GATEWAY_TEST_SMALL_SECRET"
        self.config_path = root / "serving.json"
        self.config_bytes = (json.dumps(raw, separators=(",", ":")) + "\n").encode()
        self.config_path.write_bytes(self.config_bytes)
        self.socket_path = root / "control.sock"
        self.env = os.environ.copy()
        self.env.update({
            "PYTHONPATH": str(ROOT),
            "XDG_STATE_HOME": str(root / "state"),
            "GATEWAY_TEST_SMALL_SECRET": "test-service-secret",
            "WORKER_LARGE_0_TOKEN": "test-service-secret-large",
            "WORKER_SMALL_1_TOKEN": "test-service-secret-small-1",
            "GATEWAY_CONTROL_WORKER_MARKER": str(self.marker),
            "GATEWAY_CONTROL_WORKER_INVALID": {
                "test_invalid_worker_completion_remains_uncertain_until_retirement": "missing_choice",
                "test_duplicate_worker_response_keeps_pin": "duplicate",
                "test_reasoning_worker_response_keeps_pin": "reasoning",
                "test_inconsistent_usage_keeps_pin": "inconsistent_usage",
            }.get(self._testMethodName, ""),
            "GATEWAY_CONTROL_SLOW_OPERATIONS": "1" if self._testMethodName == "test_slow_operations_keep_control_session_alive" else "",
            "GATEWAY_CONTROL_REVOKE_AFTER_AUTHORIZE": "1" if self._testMethodName == "test_revoked_dispatch_never_forwards" else "",
        })
        self.service = subprocess.Popen(
            [os.environ.get("PYTHON", "python3"), str(ROOT / "tests/gateway_control_service_fixture.py"),
             str(self.config_path), str(self.socket_path)], cwd=ROOT, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True)
        self.addCleanup(self.stop_service)
        ready_path = Path(str(self.socket_path) + ".ready")
        deadline = time.monotonic() + 30
        while not ready_path.exists() and self.service.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready_path.exists():
            if self.service.poll() is None:
                os.killpg(self.service.pid, signal.SIGKILL)
            _out, err = self.service.communicate(timeout=5)
            self.fail(f"Python service fixture did not become ready; stderr={err}")
        ready = self.service.stdout.readline()
        self.assertTrue(ready, "Python lifecycle fixture exited before readiness.")
        startup = json.loads(ready)
        self.assertTrue(startup["ready"])
        self.worker_group = startup["worker_groups"]["small-0"]

    def run_client(self, mode, worker_id="small-0"):
        return subprocess.run(
            [str(self.client), str(self.socket_path), hashlib.sha256(self.config_bytes).hexdigest(),
             str(self.config_path), worker_id, SMALL_MODEL, mode], cwd=ROOT, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)

    def stop_service(self):
        if self.service.poll() is None:
            try:
                self.service.stdin.write("stop\n")
                self.service.stdin.flush()
                self.service.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                os.killpg(self.service.pid, signal.SIGKILL)
                self.service.wait()
        _stdout, stderr = self.service.communicate()
        for stream in (self.service.stdin, self.service.stdout, self.service.stderr):
            if stream is not None and not stream.closed:
                stream.close()
        if self.service.returncode not in (0, None):
            self.fail(f"Python lifecycle fixture failed: {stderr}")

    def assert_worker_group_gone(self):
        with self.assertRaises(ProcessLookupError):
            os.killpg(self.worker_group, 0)

    def assert_forwarded_once(self):
        packets = [json.loads(line) for line in self.marker.read_text().splitlines()]
        self.assertEqual(packets, [{"id": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
                                   "request": {
                                       "model": SMALL_MODEL,
                                       "messages": [{"role": "user", "content": "local acceptance"}],
                                       "max_tokens": 1, "temperature": 0, "top_p": 1,
                                       "n": 1, "seed": 0, "top_k": -1, "min_p": 0,
                                       "presence_penalty": 0, "frequency_penalty": 0,
                                       "repetition_penalty": 1, "ignore_eos": False,
                                       "min_tokens": 0, "stop_token_ids": [7],
                                       "skip_special_tokens": True, "return_token_ids": True,
                                       "chat_template_kwargs": {"enable_thinking": False},
                                       "stream": False}}])

    def test_authorized_dispatch_reaches_worker_once_and_settles_both_owners(self):
        result = self.run_client("complete")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("verified JSON EOF", result.stdout)
        self.assert_forwarded_once()
        self.assert_worker_group_gone()

    def test_mismatched_replica_is_rejected_before_pin(self):
        result = self.run_client("complete", worker_id="small-1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("admission selected a different worker", result.stderr)
        self.assertFalse(self.marker.exists())
        for _ in range(50):
            if self.run_client("owner-probe").returncode == 0:
                break
            time.sleep(0.02)
        else:
            self.fail("a rejected replica left ownership pinned")

    def test_revoked_dispatch_never_forwards(self):
        result = self.run_client("complete")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NotReady", result.stderr)
        self.assertFalse(self.marker.exists())
        self.assertNotEqual(self.run_client("owner-probe").returncode, 0)
        self.service.stdin.write("recover\n")
        self.service.stdin.flush()
        recovered = json.loads(self.service.stdout.readline())
        self.assertEqual(recovered["pins"], 0)
        self.assert_worker_group_gone()

    def test_queued_request_keeps_control_session_alive(self):
        result = self.run_client("queued")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_forwarded_once()
        self.assert_worker_group_gone()

    def test_slow_operations_keep_control_session_alive(self):
        result = self.run_client("complete")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_forwarded_once()
        self.assert_worker_group_gone()

    def test_invalid_worker_completion_remains_uncertain_until_retirement(self):
        self.assert_invalid_completion("completion contract")

    def test_duplicate_worker_response_keeps_pin(self):
        self.assert_invalid_completion("duplicate JSON object key")

    def test_reasoning_worker_response_keeps_pin(self):
        self.assert_invalid_completion("completion contract")

    def test_inconsistent_usage_keeps_pin(self):
        self.assert_invalid_completion("completion contract")

    def assert_invalid_completion(self, expected_error):
        result = self.run_client("complete")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(expected_error, result.stderr)
        self.assert_forwarded_once()
        self.assertNotEqual(self.run_client("owner-probe").returncode, 0)
        self.service.stdin.write("recover\n")
        self.service.stdin.flush()
        recovered = json.loads(self.service.stdout.readline())
        self.assertEqual(recovered["pins"], 0)
        self.assertEqual(recovered["recovered_generation"], 1)
        self.assert_worker_group_gone()

    def test_gateway_death_after_authorization_retains_pin_until_proven_retirement(self):
        result = self.run_client("failure")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertFalse(self.marker.exists(), "worker received bytes before a forwarding step")

        # The failed owner cannot be replaced while the authorized pin is uncertain.
        rejected = None
        for _ in range(50):
            rejected = self.run_client("owner-probe")
            if rejected.returncode != 0:
                break
            time.sleep(0.02)
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)

        self.service.stdin.write("recover\n")
        self.service.stdin.flush()
        recovered = json.loads(self.service.stdout.readline())
        self.assertEqual(recovered["recovered_generation"], 1)
        self.assertEqual(recovered["pins"], 0)
        self.assertEqual(recovered["quarantined"], [])
        self.assert_worker_group_gone()


if __name__ == "__main__":
    unittest.main()
