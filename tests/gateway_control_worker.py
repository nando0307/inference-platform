"""Small HTTP worker process used by the Python/Rust control acceptance test."""
import json
import sys
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


port = int(sys.argv[1])
model = sys.argv[2]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            result = b'{"status":"ok"}'
        elif self.path == "/v1/models":
            result = json.dumps({"data": [{"id": model}]}).encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        request = json.loads(self.rfile.read(length))
        expected_token = os.environ.get("WORKER_SMALL_0_TOKEN" if "0.5B" in model
                                       else "WORKER_LARGE_0_TOKEN")
        if (self.path != "/v1/chat/completions" or request.get("model") != model
                or self.headers.get("authorization") != f"Bearer {expected_token}"):
            self.send_error(400)
            return
        result = json.dumps({
            "id": "chatcmpl-" + self.headers.get("x-request-id", "missing"),
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.server.received = getattr(self.server, "received", 0) + 1
        marker = os.environ.get("GATEWAY_CONTROL_WORKER_MARKER")
        if marker:
            with open(marker, "a", encoding="utf-8") as evidence:
                evidence.write(self.headers.get("x-request-id", "missing") + "\n")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def log_message(self, *_args):
        pass


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
