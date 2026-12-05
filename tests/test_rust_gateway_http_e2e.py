"""Real HTTP acceptance for the Rust listener and Python-owned worker lifecycle."""
import json
import http.client
import os
import socket
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
GATEWAY = ROOT / "rust-gateway"
SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE = "Qwen/Qwen3-1.7B"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class RustGatewayHttpAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["cargo", "build", "--locked", "--manifest-path", str(GATEWAY / "Cargo.toml"),
                        "--bin", "rust-gateway"], cwd=ROOT, check=True, timeout=300)
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(GATEWAY / "Cargo.toml")],
            cwd=ROOT, text=True))
        cls.binary = Path(metadata["target_directory"]) / "debug" / "rust-gateway"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rust-gateway-http-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.marker = root / "worker-posts.jsonl"
        self.order_marker = root / "request-order.jsonl"
        self.stream_hold = root / "stream-hold"
        self.stream_hold.mkdir()
        raw = json.loads((ROOT / "configs/serving-d.json").read_text())
        for worker in raw["workers"]:
            worker["endpoint"] = f"http://127.0.0.1:{free_port()}"
        self.config = root / "serving.json"
        self.config_bytes = (json.dumps(raw, separators=(",", ":")) + "\n").encode()
        self.config.write_bytes(self.config_bytes)
        self.socket_path = root / "control.sock"
        self.port = free_port()
        self.env = os.environ.copy()
        self.env.update({
            "PYTHONPATH": str(ROOT),
            "XDG_STATE_HOME": str(root / "state"),
            "WORKER_SMALL_0_TOKEN": "small-worker-secret",
            "WORKER_LARGE_0_TOKEN": "large-worker-secret",
            "WORKER_SMALL_1_TOKEN": "small-replica-secret",
            "GATEWAY_CONTROL_WORKER_MARKER": str(self.marker),
            "GATEWAY_CONTROL_ORDER_MARKER": str(self.order_marker),
            "GATEWAY_CONTROL_STREAM_HOLD": str(self.stream_hold),
            "GATEWAY_CONTROL_STREAM_CHUNKED": "1" if self._testMethodName == "test_streaming_delivers_text_before_worker_terminal_and_settles" else "",
            "GATEWAY_CONTROL_LATE_COMPLETE": "1" if self._testMethodName == "test_late_completion_ack_settles_without_success_frames" else "",
            "GATEWAY_CONTROL_DELAY_COMPLETE": "1" if self._testMethodName in ("test_streaming_delivers_text_before_worker_terminal_and_settles", "test_late_completion_ack_settles_without_success_frames") else "",
            "GATEWAY_CONTROL_WORKER_INVALID": "missing_choice" if self._testMethodName == "test_invalid_worker_response_keeps_ownership_until_retirement" else "",
            "GATEWAY_CONTROL_STREAM_INVALID": (
                "wrong_model" if self._testMethodName == "test_stream_invalid_after_text_errors_without_done_and_keeps_ownership"
                else "truncated" if self._testMethodName == "test_stream_done_with_truncated_http_body_is_not_success"
                else ""
            ),
            "GATEWAY_CONTROL_SLOW_OPERATIONS": "1" if self._testMethodName == "test_disconnect_during_preparation_never_posts_to_worker" else "",
            "INFERENCE_API_TOKEN": "public-api-secret",
        })
        self.service = subprocess.Popen(
            [sys.executable, str(ROOT / "tests/gateway_control_service_fixture.py"), str(self.config), str(self.socket_path)],
            cwd=ROOT, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True)
        self.addCleanup(self._stop_service)
        ready_path = Path(str(self.socket_path) + ".ready")
        deadline = time.monotonic() + 30
        while not ready_path.exists() and self.service.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready_path.exists():
            _, stderr = self.service.communicate(timeout=5)
            self.fail(f"Python lifecycle fixture did not start: {stderr}")
        startup = json.loads(self.service.stdout.readline())
        self.assertTrue(startup["ready"])
        self.gateway = subprocess.Popen(
            [str(self.binary), "--config", str(self.config), "--control-socket", str(self.socket_path),
             "--bind", f"127.0.0.1:{self.port}"], cwd=ROOT, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(self._stop_gateway)
        self.base = f"http://127.0.0.1:{self.port}"
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.gateway.poll() is not None:
                _, stderr = self.gateway.communicate(timeout=5)
                self.fail(f"Rust gateway exited during startup: {stderr}")
            try:
                with urlopen(self.base + "/ready", timeout=0.2) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(0.03)
        else:
            self.fail("Rust gateway did not become ready")

    def _stop_gateway(self):
        if getattr(self, "gateway", None) is not None and self.gateway.poll() is None:
            self.gateway.terminate()
            try:
                self.gateway.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.gateway.kill()
                self.gateway.wait()
        if getattr(self, "gateway", None) is not None:
            self.gateway.communicate(timeout=5)

    def _stop_service(self):
        if getattr(self, "service", None) is not None and self.service.poll() is None:
            try:
                self.service.stdin.write("stop\n")
                self.service.stdin.flush()
                self.service.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.service.kill()
                self.service.wait()
        if getattr(self, "service", None) is not None:
            self.service.communicate(timeout=5)

    def post(self, model, extra=None, token="public-api-secret"):
        body = {"model": model, "messages": [{"role": "user", "content": "local acceptance"}], "max_tokens": 1}
        if extra:
            body.update(extra)
        request = Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                          headers={"content-type": "application/json", "authorization": f"Bearer {token}"})
        try:
            with urlopen(request, timeout=35) as response:
                return response.status, response.headers, json.loads(response.read())
        except HTTPError as error:
            return error.code, error.headers, json.loads(error.read())

    def test_both_models_use_python_authorization_and_one_worker_post(self):
        for model in (SMALL, LARGE):
            status, headers, value = self.post(model)
            self.assertEqual(status, 200, value)
            self.assertEqual(value["object"], "chat.completion")
            self.assertEqual(value["model"], model)
            request_id = headers["X-Request-ID"]
            self.assertEqual(value["id"], "chatcmpl-" + request_id)
        rows = [json.loads(line) for line in self.marker.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["request"]["model"] for row in rows}, {SMALL, LARGE})
        self.assertEqual(sum(row["request"]["n"] for row in rows), 2)
        order = [json.loads(line) for line in self.order_marker.read_text().splitlines()]
        self.assertEqual([row["event"] for row in order], ["authorized", "forwarded"] * 2)
        self.assertEqual(order[0]["request"], order[1]["request"])
        self.assertEqual(order[2]["request"], order[3]["request"])

    def test_invalid_and_unauthenticated_requests_do_not_forward(self):
        status, _, body = self.post(SMALL, {"unknown": True})
        self.assertEqual((status, body["error"]["code"]), (422, "invalid_request"))
        status, headers, body = self.post(SMALL, token="wrong")
        self.assertEqual((status, body["error"]["code"]), (401, "unauthorized"))
        self.assertIn("Bearer", headers.get("WWW-Authenticate", ""))
        self.assertFalse(self.marker.exists())

    def test_invalid_worker_response_keeps_ownership_until_retirement(self):
        status, _, body = self.post(SMALL)
        self.assertEqual((status, body["error"]["code"]), (502, "upstream_failed"))
        self.assertEqual(len(self.marker.read_text().splitlines()), 1)
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        with urlopen(request, timeout=5) as response:
            metrics = json.loads(response.read())
        self.assertEqual(metrics["uncertain_requests"], 1)
        self.assertEqual(metrics["workers"]["small-0"]["active"], 1)

        self.service.stdin.write("recover\n")
        self.service.stdin.flush()
        recovered = json.loads(self.service.stdout.readline())
        self.assertEqual(recovered["pins"], 0)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with urlopen(request, timeout=2) as response:
                metrics = json.loads(response.read())
            if metrics["uncertain_requests"] == 0:
                break
            time.sleep(0.02)
        self.assertEqual(metrics["uncertain_requests"], 0)
        self.assertEqual(metrics["workers"]["small-0"]["active"], 0)

    def test_disconnect_during_preparation_never_posts_to_worker(self):
        body = json.dumps({"model": SMALL, "messages": [{"role": "user", "content": "cancel"}], "max_tokens": 1}).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as client:
            client.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{self.port}\r\n".encode()
                + b"Content-Type: application/json\r\n"
                + b"Authorization: Bearer public-api-secret\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
        time.sleep(8)
        self.assertFalse(self.marker.exists(), "disconnected pre-authorization request reached a worker")
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        with urlopen(request, timeout=5) as response:
            metrics = json.loads(response.read())
        self.assertEqual(metrics["workers"]["small-0"]["active"], 0)

    def test_streaming_delivers_text_before_worker_terminal_and_settles(self):
        for model in (SMALL, LARGE):
            for marker in ("started", "release", "complete-ack-pending"):
                (self.stream_hold / marker).unlink(missing_ok=True)
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
            body = json.dumps({"model": model, "messages": [{"role": "user", "content": "stream acceptance"}],
                               "max_tokens": 1, "stream": True}).encode()
            connection.request("POST", "/v1/chat/completions", body=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer public-api-secret"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Type"), "text/event-stream; charset=utf-8")
            line = response.readline()
            self.assertTrue(line.startswith(b"data: "), line)
            first = json.loads(line.removeprefix(b"data: "))
            self.assertEqual(first["choices"][0]["delta"]["content"], "ok")
            self.assertEqual(response.readline(), b"\n")
            deadline = time.monotonic() + 5
            while not (self.stream_hold / "started").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue((self.stream_hold / "started").exists())
            self.assertFalse((self.stream_hold / "release").exists(),
                             "worker terminal was released before client received text")
            if model == SMALL:
                time.sleep(5.2)
                self.assertFalse((self.stream_hold / "release").exists(),
                                 "fixture unexpectedly released terminal events")
            (self.stream_hold / "release").write_text("release", encoding="utf-8")
            deadline = time.monotonic() + 5
            while not (self.stream_hold / "complete-ack-pending").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue((self.stream_hold / "complete-ack-pending").exists())
            self.assertEqual(select.select([connection.sock], [], [], 0)[0], [],
                             "successful terminal frames arrived before Python completion acknowledgement")
            rest = response.read()
            connection.close()
            events = [json.loads(line[6:]) for line in rest.splitlines() if line.startswith(b"data: {")]
            self.assertEqual(events[0]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(events[0]["choices"][0]["token_ids"], [7])
            self.assertIn(b'"completion_tokens":1', rest)
            self.assertEqual(rest.count(b"data: [DONE]"), 1)
        rows = [json.loads(line) for line in self.marker.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["request"].get("stream") is True for row in rows))
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        with urlopen(request, timeout=5) as result:
            metrics = json.loads(result.read())
        self.assertEqual(metrics["streaming"]["started"], 2)
        self.assertEqual(metrics["streaming"]["settled"], 2)
        self.assertEqual(metrics["streaming"]["bodies_with_terminal_sequence_produced"], 2)

    def test_late_completion_ack_settles_without_success_frames(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=130)
        body = json.dumps({"model": SMALL, "messages": [{"role": "user", "content": "late acknowledgement"}],
                           "max_tokens": 1, "stream": True}).encode()
        connection.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer public-api-secret"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertIn(b'"content":"ok"', response.readline())
        self.assertEqual(response.readline(), b"\n")
        deadline = time.monotonic() + 5
        while not (self.stream_hold / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue((self.stream_hold / "started").exists())
        time.sleep(118)
        (self.stream_hold / "release").write_text("release", encoding="utf-8")
        output = response.read()
        connection.close()
        self.assertIn(b'"code":"request_timeout"', output)
        self.assertNotIn(b'"finish_reason":"stop"', output)
        self.assertNotIn(b'"completion_tokens":1', output)
        self.assertNotIn(b"data: [DONE]", output)
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        with urlopen(request, timeout=5) as result:
            metrics = json.loads(result.read())
        self.assertEqual(metrics["uncertain_requests"], 0)
        self.assertEqual(metrics["workers"]["small-0"]["active"], 0)
        self.assertEqual(metrics["streaming"]["settled"], 1)
        with urlopen(self.base + "/ready", timeout=5) as result:
            self.assertEqual(result.status, 200)

    def test_stream_invalid_after_text_errors_without_done_and_keeps_ownership(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        body = json.dumps({"model": SMALL, "messages": [{"role": "user", "content": "bad stream"}],
                           "max_tokens": 1, "stream": True}).encode()
        connection.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer public-api-secret"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        output = response.read()
        connection.close()
        self.assertIn(b'"content":"ok"', output)
        self.assertIn(b'"code":"upstream_failed"', output)
        self.assertNotIn(b"data: [DONE]", output)
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        with urlopen(request, timeout=5) as result:
            metrics = json.loads(result.read())
        self.assertEqual(metrics["uncertain_requests"], 1)
        self.assertEqual(metrics["workers"]["small-0"]["active"], 1)
        self.assertEqual(metrics["streaming"]["bodies_with_terminal_sequence_produced"], 0)
        self.service.stdin.write("recover\n")
        self.service.stdin.flush()
        self.assertEqual(json.loads(self.service.stdout.readline())["pins"], 0)

    def test_stream_done_with_truncated_http_body_is_not_success(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        body = json.dumps({"model": SMALL, "messages": [{"role": "user", "content": "truncated stream"}],
                           "max_tokens": 1, "stream": True}).encode()
        connection.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer public-api-secret"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        output = response.read()
        connection.close()
        self.assertIn(b'"content":"ok"', output)
        self.assertIn(b'"code":"upstream_failed"', output)
        self.assertNotIn(b"data: [DONE]", output)
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        with urlopen(request, timeout=5) as result:
            metrics = json.loads(result.read())
        self.assertEqual(metrics["uncertain_requests"], 1)
        self.assertEqual(metrics["workers"]["small-0"]["active"], 1)

    def test_client_disconnect_after_text_does_not_cancel_upstream_ownership(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        body = json.dumps({"model": SMALL, "messages": [{"role": "user", "content": "disconnect"}],
                           "max_tokens": 1, "stream": True}).encode()
        connection.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer public-api-secret"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertIn(b'"content":"ok"', response.readline())
        self.assertEqual(response.readline(), b"\n")
        deadline = time.monotonic() + 5
        while not (self.stream_hold / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue((self.stream_hold / "started").exists())
        connection.close()
        (self.stream_hold / "release").write_text("release", encoding="utf-8")
        request = Request(self.base + "/metrics", headers={"authorization": "Bearer public-api-secret"})
        deadline = time.monotonic() + 10
        metrics = None
        while time.monotonic() < deadline:
            with urlopen(request, timeout=2) as result:
                metrics = json.loads(result.read())
            if metrics["uncertain_requests"] == 0 and metrics["workers"]["small-0"]["active"] == 0:
                break
            time.sleep(0.05)
        self.assertEqual(metrics["uncertain_requests"], 0)
        self.assertEqual(metrics["workers"]["small-0"]["active"], 0)
        self.assertGreaterEqual(metrics["streaming"]["settled"], 1)
        self.assertGreaterEqual(metrics["streaming"]["client_disconnects"], 1)


if __name__ == "__main__":
    unittest.main()
