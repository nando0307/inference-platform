"""Small TCP worker used by live-placement acceptance tests."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


WORKER = os.environ["FIXTURE_WORKER_ID"]
MODEL = os.environ["FIXTURE_MODEL"]
TOKEN_FILE = Path(os.environ["FIXTURE_TOKEN_FILE"])
EVENT_FILE = Path(os.environ["FIXTURE_EVENT_FILE"])
MODE_FILE = Path(os.environ["FIXTURE_MODE_FILE"])
DRAIN_PENDING = Path(os.environ["FIXTURE_DRAIN_PENDING"])
DRAIN_RELEASE = Path(os.environ["FIXTURE_DRAIN_RELEASE"])
PROBE_PENDING = Path(os.environ["FIXTURE_PROBE_PENDING"])
PROBE_RELEASE = Path(os.environ["FIXTURE_PROBE_RELEASE"])


def event(record):
    EVENT_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with EVENT_FILE.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def send_json(self, payload, status=200, content_type="application/json"):
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "ok"})
        elif self.path == "/v1/models":
            self.send_json({"data": [{"id": MODEL}]})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(size))
        request_id = self.headers.get("X-Request-ID", "")
        token = TOKEN_FILE.read_text(encoding="utf-8")
        authorized = self.headers.get("Authorization") == f"Bearer {token}"
        event({"kind": "completion", "worker": WORKER, "request_id": request_id,
               "model": body.get("model"), "authorized": authorized})
        if not authorized or body.get("model") != MODEL:
            self.send_json({"error": "unauthorized or wrong model"}, 401)
            return
        if WORKER == "small-0" and PROBE_PENDING.exists():
            deadline = time.monotonic() + 10
            while not PROBE_RELEASE.exists() and time.monotonic() < deadline:
                time.sleep(0.002)
            if not PROBE_RELEASE.exists():
                self.send_json({"error": "attribution barrier timed out"}, 504)
                return
            PROBE_PENDING.unlink(missing_ok=True)
            PROBE_RELEASE.unlink(missing_ok=True)
        if WORKER == "small-1" and DRAIN_PENDING.exists():
            deadline = time.monotonic() + 10
            while not DRAIN_RELEASE.exists() and time.monotonic() < deadline:
                time.sleep(0.002)
            if not DRAIN_RELEASE.exists():
                self.send_json({"error": "drain barrier timed out"}, 504)
                return
            DRAIN_PENDING.unlink(missing_ok=True)
            DRAIN_RELEASE.unlink(missing_ok=True)
        mode = MODE_FILE.read_text(encoding="utf-8").strip() if MODE_FILE.exists() else "valid"
        completion = {
            "id": "chatcmpl-" + request_id, "object": "chat.completion", "created": 1,
            "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "prompt_token_ids": [1],
        }
        if mode == "wrong_model":
            completion["model"] = "wrong-model"
        elif mode == "wrong_identity":
            completion["id"] = "chatcmpl-wrong"
        elif mode == "invalid_usage":
            completion["usage"]["total_tokens"] = 9
        elif mode == "invalid_finish":
            completion["choices"][0]["finish_reason"] = "tool_calls"
        elif mode == "oversized":
            completion["choices"][0]["message"]["content"] = "x" * (1024 * 1024 + 8)
        if mode == "duplicate_key":
            duplicate = ("{\"id\":\"chatcmpl-" + request_id + "\",\"object\":\"chat.completion\","
                         "\"created\":1,\"model\":\"" + MODEL + "\",\"model\":\"" + MODEL + "\","
                         "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hello\"},"
                         "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,"
                         "\"completion_tokens\":1,\"total_tokens\":2},\"prompt_token_ids\":[1]}").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(duplicate)))
            self.end_headers()
            self.wfile.write(duplicate)
            return
        if mode == "truncated":
            raw = json.dumps(completion).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw) + 100))
            self.end_headers()
            self.wfile.write(raw[: min(64, len(raw))])
            self.wfile.flush()
            self.close_connection = True
            return
        self.send_json(completion)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
