"""Small HTTP worker process used by the Python/Rust control acceptance test."""

import json
import sys
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


port = int(sys.argv[1])
model = sys.argv[2]
token_env = sys.argv[3]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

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
        expected_token = os.environ.get(token_env)
        if (
            self.path != "/v1/chat/completions"
            or request.get("model") != model
            or request.get("stop_token_ids") != [7]
            or request.get("temperature") != 0
            or request.get("top_p") != 1
            or self.headers.get("authorization") != f"Bearer {expected_token}"
        ):
            self.send_error(400)
            return
        delay_ms = int(os.environ.get("GATEWAY_COMPARISON_DELAY_MS", "0"))
        if delay_ms:
            time.sleep(delay_ms / 1000)
        if request.get("stream") is True:
            marker = os.environ.get("GATEWAY_CONTROL_WORKER_MARKER")
            if marker:
                with open(marker, "a", encoding="utf-8") as evidence:
                    evidence.write(
                        json.dumps(
                            {
                                "id": self.headers.get("x-request-id", "missing"),
                                "request": request,
                            }
                        )
                        + "\n"
                    )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream; charset=utf-8")
            invalid_mode = os.environ.get("GATEWAY_CONTROL_STREAM_INVALID")
            chunked = os.environ.get("GATEWAY_CONTROL_STREAM_CHUNKED") == "1"
            if invalid_mode == "truncated":
                self.send_header("content-length", "100000")
            elif chunked:
                self.send_header("transfer-encoding", "chunked")
            self.end_headers()

            def write_sse(payload):
                if chunked:
                    self.wfile.write(
                        f"{len(payload):X}\r\n".encode() + payload + b"\r\n"
                    )
                else:
                    self.wfile.write(payload)
                self.wfile.flush()

            common = {
                "id": "chatcmpl-" + self.headers.get("x-request-id", "missing"),
                "object": "chat.completion.chunk",
                "created": 1,
                "model": model,
            }
            first = {
                **common,
                "prompt_token_ids": [11],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "ok"},
                        "finish_reason": None,
                        "token_ids": [13],
                    }
                ],
            }
            write_sse(("data: " + json.dumps(first) + "\n\n").encode())
            hold = os.environ.get("GATEWAY_CONTROL_STREAM_HOLD")
            if hold:
                from pathlib import Path

                directory = Path(hold)
                (directory / "started").write_text("started", encoding="utf-8")
                deadline = time.monotonic() + (
                    130 if os.environ.get("GATEWAY_CONTROL_LATE_COMPLETE") else 15
                )
                while (
                    not (directory / "release").exists() and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
            finish = {
                **common,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop", "token_ids": [7]}
                ],
            }
            if os.environ.get("GATEWAY_CONTROL_STREAM_INVALID") == "wrong_model":
                finish["model"] = "unexpected-model"
            usage = {
                **common,
                "choices": [],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
            for event in (finish, usage):
                write_sse(("data: " + json.dumps(event) + "\n\n").encode())
            write_sse(b"data: [DONE]\n\n")
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            if invalid_mode == "truncated":
                self.close_connection = True
                return
            self.close_connection = True
            return
        result = {
            "id": "chatcmpl-" + self.headers.get("x-request-id", "missing"),
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "prompt_token_ids": [11],
        }
        invalid = os.environ.get("GATEWAY_CONTROL_WORKER_INVALID")
        if invalid == "missing_choice":
            result["choices"] = [{"finish_reason": "stop"}]
        elif invalid == "reasoning":
            result["choices"][0]["message"]["reasoning_content"] = "hidden"
        elif invalid == "inconsistent_usage":
            result["usage"]["completion_tokens"] = 0
        result = json.dumps(result)
        if invalid == "duplicate":
            result = result.replace(
                '"object": "chat.completion"',
                '"object": "chat.completion", "object": "chat.completion"',
            )
        result = result.encode()
        self.server.received = getattr(self.server, "received", 0) + 1
        marker = os.environ.get("GATEWAY_CONTROL_WORKER_MARKER")
        if marker:
            with open(marker, "a", encoding="utf-8") as evidence:
                evidence.write(
                    json.dumps(
                        {
                            "id": self.headers.get("x-request-id", "missing"),
                            "request": request,
                        }
                    )
                    + "\n"
                )
        order_marker = os.environ.get("GATEWAY_CONTROL_ORDER_MARKER")
        if order_marker:
            with open(order_marker, "a", encoding="utf-8") as evidence:
                evidence.write(
                    json.dumps(
                        {
                            "event": "forwarded",
                            "request": self.headers.get("x-request-id", "missing"),
                        }
                    )
                    + "\n"
                )
        if os.environ.get("GATEWAY_CONTROL_SLOW_OPERATIONS"):
            time.sleep(6)
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def log_message(self, *_args):
        pass


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
