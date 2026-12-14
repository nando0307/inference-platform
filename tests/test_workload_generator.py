import asyncio
import hashlib
import json
import tempfile
import threading
from time import sleep
import unittest
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import Random
from unittest.mock import AsyncMock, patch

import httpx

from benchmarks.workload_generator.arrivals import arrivals
from benchmarks.workload_generator.cli import main as workload_main
from benchmarks.workload_generator.config import load_scenario
from benchmarks.workload_generator.executor import (
    _request,
    _sse_events,
    _strict_json,
    replay_trace,
)
from benchmarks.workload_generator.prompts import PromptProvider
from benchmarks.workload_generator.recorder import summarize_results, write_results
from benchmarks.workload_generator.trace import (
    generate_trace,
    metadata,
    read_trace,
    write_trace,
)

ROOT = Path(__file__).resolve().parents[1]
S = "Qwen/Qwen2.5-0.5B-Instruct"
L = "Qwen/Qwen3-1.7B"


class WorkloadGeneratorTests(unittest.TestCase):
    def test_all_scenario_files_validate(self):
        paths = sorted((ROOT / "configs/workloads").glob("*.json"))
        for path in paths:
            with self.subTest(path=path.name):
                scenario = load_scenario(path)
                self.assertEqual(scenario.phases[0].start_s, 0)
                self.assertEqual(scenario.phases[-1].end_s, scenario.duration_s)

    def test_fifteen_minute_phase_boundaries_and_zero_traffic(self):
        scenario = load_scenario(ROOT / "configs/workloads/mixed_15min.json")
        self.assertEqual(
            [(phase.start_s, phase.end_s) for phase in scenario.phases],
            [(0, 180), (180, 360), (360, 540), (540, 720), (720, 900)],
        )
        records = generate_trace(scenario)
        self.assertTrue(records)
        self.assertLessEqual(max(row["scheduled_offset_s"] for row in records), 720)
        self.assertEqual(scenario.duration_s, 900)

    def test_independent_seed_streams_keep_arrivals_stable_when_prompt_changes(self):
        scenario = load_scenario(ROOT / "configs/workloads/balanced.json")
        first = generate_trace(scenario, prompt_provider=PromptProvider())

        class DifferentPrompts(PromptProvider):
            def prompt(self, model, profile, index):
                messages, count = super().prompt(model, profile, index)
                return [{"role": "user", "content": "different"}], count

        second = generate_trace(scenario, prompt_provider=DifferentPrompts())
        self.assertEqual(
            [row["scheduled_offset_s"] for row in first],
            [row["scheduled_offset_s"] for row in second],
        )
        self.assertEqual(
            [row["model"] for row in first], [row["model"] for row in second]
        )
        self.assertNotEqual(
            [row["messages"] for row in first], [row["messages"] for row in second]
        )

    def test_same_seed_produces_same_trace(self):
        scenario = load_scenario(ROOT / "configs/workloads/mixed_15min.json")
        self.assertEqual(generate_trace(scenario), generate_trace(scenario))

    def test_trace_metadata_is_separate_and_round_trips(self):
        scenario = load_scenario(ROOT / "configs/workloads/balanced.json")
        records = generate_trace(scenario)
        path = ROOT / "tests/.tmp-workload-trace.jsonl"
        try:
            write_trace(records, metadata(scenario, records), path)
            self.assertEqual(read_trace(path), records)
            saved = json.loads(path.with_suffix(".meta.json").read_text())
            self.assertEqual(saved["trace_schema_version"], 1)
            self.assertEqual(saved["request_count"], len(records))
        finally:
            path.unlink(missing_ok=True)
            path.with_suffix(".meta.json").unlink(missing_ok=True)

    def test_result_bundle_collision_preserves_existing_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            for suffix in (".summary.json", ".run.json"):
                with self.subTest(suffix=suffix):
                    result_path = Path(temp) / (suffix[1:] + ".jsonl")
                    existing = result_path.with_suffix(suffix)
                    existing.write_text("prior operator artifact")
                    with self.assertRaises(FileExistsError):
                        write_results(
                            [{"status": "success"}],
                            result_path,
                            run_metadata={"complete": True},
                        )
                    self.assertEqual(existing.read_text(), "prior operator artifact")
                    self.assertFalse(result_path.exists())
                    self.assertFalse(
                        result_path.with_suffix(
                            ".run.json"
                            if suffix == ".summary.json"
                            else ".summary.json"
                        ).exists()
                    )

    def test_generic_replay_records_results_without_gateway_preflight(self):
        seen = []

        class Endpoint(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                self.send_error(404)

            def do_POST(self):
                seen.append(self.path)
                request = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                body = json.dumps(
                    {
                        "id": "chatcmpl-id",
                        "object": "chat.completion",
                        "model": request["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "total_tokens": 2,
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Request-ID", "id")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp) / "trace.jsonl"
            output = Path(temp) / "results.jsonl"
            record = {
                "trace_schema_version": 1,
                "trace_id": "t",
                "request_id": "r",
                "scenario_id": "fixture",
                "phase_id": "active",
                "scheduled_offset_s": 0,
                "model": S,
                "model_revision": "rev",
                "stream": False,
                "actual_prompt_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
                "temperature": 0,
                "top_p": 1,
                "request_timeout_s": 2,
            }
            write_trace(
                [record],
                {"trace_schema_version": 1, "request_count": 1, "duration_s": 0.02},
                trace,
            )
            self.assertEqual(
                workload_main(
                    [
                        "replay",
                        "--trace",
                        str(trace),
                        "--endpoint",
                        f"http://127.0.0.1:{server.server_port}",
                        "--output",
                        str(output),
                    ]
                ),
                0,
            )
            self.assertEqual(
                json.loads(output.read_text().splitlines()[0])["status"], "success"
            )
            self.assertEqual(seen, ["/v1/chat/completions"])
            self.assertFalse(output.with_suffix(".run.json").exists())

    def test_gateway_preflight_requires_evidence_before_network_or_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trace = root / "trace.jsonl"
            write_trace(
                [{"trace_schema_version": 1, "request_id": "r"}],
                {
                    "trace_schema_version": 1,
                    "request_count": 1,
                    "duration_s": 900,
                    "trace_id": "t",
                    "models": {S: {"revision": "rev"}},
                },
                trace,
            )
            config = root / "config.json"
            config.write_text(json.dumps({"workers": [{"id": "w", "model": S}]}))
            binary = root / "rust-gateway"
            binary.write_bytes(b"release binary")
            manifest = root / "runtime.json"
            manifest.write_text(
                json.dumps(
                    {
                        "worker": {"python": "3.12"},
                        "gateway": {
                            "python": {
                                "python": "3.12",
                                "fastapi": "fixture",
                                "uvicorn": "fixture",
                            },
                            "rust": {
                                "rustc": "fixture",
                                "release_binary_sha256": hashlib.sha256(
                                    binary.read_bytes()
                                ).hexdigest(),
                            },
                        },
                        "hardware": {"kind": "cpu-fixture"},
                    }
                )
            )
            for side, absent in (
                ("python", "--config"),
                ("rust", "--config"),
                ("python", "--server-runtime-manifest"),
                ("rust", "--server-runtime-manifest"),
                ("rust", "--rust-binary"),
            ):
                with self.subTest(side=side, absent=absent):
                    output = root / f"{side}-{absent}.jsonl"
                    command = [
                        "replay",
                        "--trace",
                        str(trace),
                        "--endpoint",
                        "http://gateway",
                        "--output",
                        str(output),
                        "--implementation",
                        side,
                        "--config",
                        str(config),
                        "--server-runtime-manifest",
                        str(manifest),
                        "--rust-binary",
                        str(binary),
                    ]
                    command = [
                        value
                        for index, value in enumerate(command)
                        if value != absent
                        and (index == 0 or command[index - 1] != absent)
                    ]
                    with (
                        patch(
                            "httpx.AsyncClient",
                            side_effect=AssertionError("network reached"),
                        ),
                        patch(
                            "benchmarks.workload_generator.cli.replay_trace",
                            side_effect=AssertionError("replay reached"),
                        ),
                    ):
                        with self.assertRaises(SystemExit):
                            workload_main(command)
                    self.assertFalse(output.exists())
                    self.assertFalse(list(root.glob(".*.partial-*")))
            for side, field in (
                ("python", "worker"),
                ("python", "gateway"),
                ("rust", "worker"),
                ("rust", "gateway"),
            ):
                with self.subTest(side=side, field=field):
                    original = manifest.read_bytes()
                    data = json.loads(original)
                    if field == "worker":
                        data["worker"] = {}
                    else:
                        data["gateway"][side] = {}
                    manifest.write_text(json.dumps(data))
                    with patch(
                        "httpx.AsyncClient",
                        side_effect=AssertionError("network reached"),
                    ):
                        with self.assertRaises(SystemExit):
                            workload_main(
                                [
                                    "replay",
                                    "--trace",
                                    str(trace),
                                    "--endpoint",
                                    "http://gateway",
                                    "--output",
                                    str(root / "empty-versions.jsonl"),
                                    "--implementation",
                                    side,
                                    "--config",
                                    str(config),
                                    "--server-runtime-manifest",
                                    str(manifest),
                                    "--rust-binary",
                                    str(binary),
                                ]
                            )
                    manifest.write_bytes(original)
            original = manifest.read_bytes()
            data = json.loads(original)
            data["gateway"]["rust"]["release_binary_sha256"] = "0" * 64
            manifest.write_text(json.dumps(data))
            with patch(
                "httpx.AsyncClient", side_effect=AssertionError("network reached")
            ):
                with self.assertRaises(SystemExit):
                    workload_main(
                        [
                            "replay",
                            "--trace",
                            str(trace),
                            "--endpoint",
                            "http://gateway",
                            "--output",
                            str(root / "wrong-binary.jsonl"),
                            "--implementation",
                            "rust",
                            "--config",
                            str(config),
                            "--server-runtime-manifest",
                            str(manifest),
                            "--rust-binary",
                            str(binary),
                        ]
                    )
            manifest.write_bytes(original)
            binary.unlink()
            with patch(
                "httpx.AsyncClient", side_effect=AssertionError("network reached")
            ):
                with self.assertRaises(FileNotFoundError):
                    workload_main(
                        [
                            "replay",
                            "--trace",
                            str(trace),
                            "--endpoint",
                            "http://gateway",
                            "--output",
                            str(root / "missing-binary.jsonl"),
                            "--implementation",
                            "rust",
                            "--config",
                            str(config),
                            "--server-runtime-manifest",
                            str(manifest),
                            "--rust-binary",
                            str(binary),
                        ]
                    )
            config.write_text(json.dumps({"workers": []}))
            with patch(
                "httpx.AsyncClient", side_effect=AssertionError("network reached")
            ):
                with self.assertRaises(SystemExit):
                    workload_main(
                        [
                            "replay",
                            "--trace",
                            str(trace),
                            "--endpoint",
                            "http://gateway",
                            "--output",
                            str(root / "empty.jsonl"),
                            "--implementation",
                            "python",
                            "--config",
                            str(config),
                            "--server-runtime-manifest",
                            str(manifest),
                        ]
                    )

    def test_gateway_run_persists_incomplete_reason_for_limits_and_readiness(self):
        class Response:
            def __init__(self, status_code, body):
                self.status_code, self.body = status_code, body

            def json(self):
                return self.body

        class Client:
            def __init__(self, *_args, **_kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                pass

            async def get(self, url):
                if url.endswith("/ready"):
                    ready_calls.append(1)
                    return Response(
                        503 if lose_ready and len(ready_calls) > 1 else 200, {}
                    )
                if url.endswith("/health"):
                    return Response(200, {})
                return Response(
                    200,
                    {
                        "models": {S: {"ready": 1}},
                        "workers": {
                            "w": {
                                "state": "ready",
                                "model": S,
                                "in_flight": 0,
                                "queued": 0,
                            }
                        },
                        "uncertain_requests": 0,
                    },
                )

        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp) / "trace.jsonl"
            config = Path(temp) / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "workers": [{"id": "w", "model": S}],
                        "models": [{"id": S, "revision": "rev"}],
                    }
                )
            )
            manifest = Path(temp) / "runtime.json"
            manifest.write_text(
                json.dumps(
                    {
                        "worker": {"python": "3.12"},
                        "gateway": {
                            "python": {
                                "python": "3.12",
                                "fastapi": "fixture",
                                "uvicorn": "fixture",
                            }
                        },
                        "hardware": {"kind": "cpu-fixture"},
                    }
                )
            )
            write_trace(
                [{"trace_schema_version": 1, "request_id": "r"}],
                {
                    "trace_schema_version": 1,
                    "request_count": 1,
                    "duration_s": 0,
                    "trace_id": "t",
                    "models": {S: {"revision": "rev"}},
                },
                trace,
            )
            for lose_ready, limited, reason in (
                (False, True, "client_limited"),
                (True, False, "post_replay_readiness_lost"),
                (False, False, "interrupted"),
                (False, False, "collision"),
                (False, False, "callback_error"),
                (False, False, "metadata_error"),
            ):
                with self.subTest(reason=reason):
                    ready_calls = []
                    output = Path(temp) / f"{reason}.jsonl"
                    row = {
                        "status": "not_submitted" if limited else "success",
                        "actual_submit_offset_s": None if limited else 0,
                        "scheduling_delay_ms": None if limited else 0,
                    }

                    async def simulated_replay(*_args, **kwargs):
                        if reason == "interrupted":
                            kwargs["on_result"](row)
                            raise KeyboardInterrupt
                        if reason == "callback_error":
                            with patch(
                                "benchmarks.workload_generator.cli.os.fsync",
                                side_effect=OSError("disk full"),
                            ):
                                kwargs["on_result"](row)
                        if reason == "metadata_error":
                            kwargs["on_result"](row)
                        if reason == "collision":
                            kwargs["on_result"](row)
                            output.with_suffix(".run.json").write_text(
                                "prior operator artifact"
                            )
                        return [row]

                    with (
                        patch("httpx.AsyncClient", Client),
                        patch(
                            "benchmarks.workload_generator.cli._request",
                            new_callable=AsyncMock,
                            return_value={
                                "status": "success",
                                "model": S,
                                "http_status": 200,
                            },
                        ),
                        patch(
                            "benchmarks.workload_generator.cli.replay_trace",
                            new_callable=AsyncMock,
                            side_effect=simulated_replay,
                        ),
                        patch(
                            "benchmarks.workload_generator.cli.version",
                            side_effect=RuntimeError("metadata"),
                        )
                        if reason == "metadata_error"
                        else nullcontext(),
                    ):
                        command = [
                            "replay",
                            "--trace",
                            str(trace),
                            "--endpoint",
                            "http://gateway",
                            "--output",
                            str(output),
                            "--implementation",
                            "python",
                            "--pair-number",
                            "1",
                            "--config",
                            str(config),
                            "--source-commit",
                            "a" * 40,
                            "--server-runtime-manifest",
                            str(manifest),
                        ]
                        if reason in ("collision", "callback_error", "metadata_error"):
                            with self.assertRaises(
                                {
                                    "collision": FileExistsError,
                                    "callback_error": OSError,
                                    "metadata_error": RuntimeError,
                                }[reason]
                            ):
                                workload_main(command)
                        else:
                            self.assertEqual(workload_main(command), 0)
                    if reason in ("collision", "callback_error", "metadata_error"):
                        if reason == "collision":
                            self.assertEqual(
                                output.with_suffix(".run.json").read_text(),
                                "prior operator artifact",
                            )
                        else:
                            self.assertFalse(output.with_suffix(".run.json").exists())
                        self.assertFalse(output.exists())
                        self.assertFalse(output.with_suffix(".summary.json").exists())
                        self.assertFalse(list(Path(temp).glob(".*.partial-*")))
                        continue
                    run = json.loads(output.with_suffix(".run.json").read_text())
                    self.assertEqual(run["status"], "incomplete")
                    self.assertFalse(run["complete"])
                    self.assertEqual(run["incomplete_reason"], reason)
                    self.assertEqual(
                        json.loads(output.read_text().splitlines()[0])["status"],
                        row["status"],
                    )
                    saved_summary = json.loads(
                        output.with_suffix(".summary.json").read_text()
                    )
                    self.assertEqual(saved_summary["status"], "incomplete")
                    self.assertEqual(saved_summary["incomplete_reason"], reason)
                    self.assertFalse(list(Path(temp).glob(".*.partial-*")))

    def test_arrival_processes_are_seeded(self):
        self.assertEqual(
            list(arrivals(0, 10, 1, "poisson", Random(7))),
            list(arrivals(0, 10, 1, "poisson", Random(7))),
        )
        self.assertNotEqual(
            list(arrivals(0, 10, 1, "poisson", Random(7))),
            list(arrivals(0, 10, 1, "poisson", Random(8))),
        )

    def test_accuracy_summary_flags_client_limits_and_percentiles(self):
        results = [
            {
                "status": "success",
                "actual_submit_offset_s": 0.1,
                "scheduling_delay_ms": 1,
            },
            {
                "status": "not_submitted",
                "actual_submit_offset_s": None,
                "scheduling_delay_ms": None,
            },
        ]
        summary = summarize_results(results, intended_count=2)
        self.assertEqual(summary["scheduled_requests"], 2)
        self.assertEqual(summary["submitted_requests"], 1)
        self.assertTrue(summary["limited_by_client"])
        self.assertEqual(summary["scheduling_delay_ms"]["p99"], 1)


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    def _record(self, *, stream=False):
        return {
            "request_id": "r1",
            "scenario_id": "test",
            "phase_id": "active",
            "scheduled_offset_s": 0,
            "model": S,
            "model_revision": "rev",
            "trace_id": "t",
            "messages": [{"role": "user", "content": "hello"}],
            "actual_prompt_tokens": 1,
            "max_tokens": 2,
            "temperature": 0,
            "top_p": 1,
            "stream": stream,
            "request_timeout_s": 2,
        }

    async def test_http_200_error_or_wrong_identity_is_not_success(self):
        cases = [
            ({"error": {"code": "failed"}}, "invalid_completion_object"),
            (
                {
                    "id": "chatcmpl-id",
                    "object": "chat.completion",
                    "model": "wrong",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                    "prompt_token_ids": [11],
                },
                "model_mismatch",
            ),
        ]
        for payload, expected in cases:

            async def handler(_request, payload=payload):
                return httpx.Response(200, json=payload, headers={"x-request-id": "id"})

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler), trust_env=False
            ) as client:
                result = await _request(client, "http://gateway", self._record(), 0)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error_code"], expected)

    async def test_json_requires_finish_usage_identity_and_complete_contract(self):
        payload = {
            "id": "chatcmpl-id",
            "object": "chat.completion",
            "model": S,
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

        async def handler(_request):
            return httpx.Response(200, json=payload, headers={"x-request-id": "id"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            result = await _request(client, "http://gateway", self._record(), 0)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["completion_tokens"], 1)

    async def test_nonempty_json_and_sse_text_require_output_tokens(self):
        common = {"id": "chatcmpl-id", "model": S}
        json_body = {
            **common,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "text"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
        }

        async def json_handler(_request):
            return httpx.Response(200, json=json_body, headers={"x-request-id": "id"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(json_handler), trust_env=False
        ) as client:
            result = await _request(client, "http://gateway", self._record(), 0)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "completion_usage_mismatch")
        self.assertIsNone(result["completion_tokens"])

        chunks = [
            {
                **common,
                "object": "chat.completion.chunk",
                "prompt_token_ids": [11],
                "choices": [
                    {"index": 0, "delta": {"content": "text"}, "finish_reason": None}
                ],
            },
            {
                **common,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
            {
                **common,
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 0,
                    "total_tokens": 1,
                },
            },
        ]
        body = (
            "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
            + "data: [DONE]\n\n"
        )

        async def stream_handler(_request):
            return httpx.Response(
                200,
                content=body.encode(),
                headers={"x-request-id": "id", "content-type": "text/event-stream"},
            )

        original_json = _strict_json

        def delayed_chunk(data):
            chunk = original_json(data)
            if isinstance(chunk, dict) and chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content"):
                sleep(.01)
            return chunk

        with patch("benchmarks.workload_generator.executor._strict_json", delayed_chunk):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(stream_handler), trust_env=False
            ) as client:
                result = await _request(
                    client, "http://gateway", self._record(stream=True), 0
                )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "completion_usage_mismatch")
        self.assertIsNotNone(result["first_text_ms"])
        self.assertAlmostEqual(result["first_text_ms"],
                               (result["first_text_offset_s"] - result["actual_submit_offset_s"]) * 1000,
                               delta=2)
        self.assertIsNone(result["completion_tokens"])

    async def test_sse_done_without_finish_and_usage_is_failure(self):
        async def handler(_request):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-request-id": "id"},
                content=b"data: [DONE]\n\n",
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            result = await _request(
                client, "http://gateway", self._record(stream=True), 0
            )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "incomplete_terminal")

    async def test_sse_parser_handles_bom_crlf_multiline_and_arbitrary_byte_splits(
        self,
    ):
        body = '\ufeff: prelude\r\ndata: {"ok":\r\ndata: 1}\r\n\r\ndata: [DONE]\r\n\r\n'.encode()

        class OneByteStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for byte in body:
                    yield bytes([byte])

        response = httpx.Response(200, stream=OneByteStream())
        events = [event async for event in _sse_events(response)]
        self.assertEqual(events, ['{"ok":\n1}', "[DONE]"])

    async def test_sse_parser_rejects_data_after_done_and_truncated_events(self):
        for body, expected in (
            (b"data: [DONE]\n\ndata: late\n\n", "incomplete_terminal"),
            (b"data: incomplete", "truncated_sse_event"),
        ):

            async def handler(_request, body=body):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream", "x-request-id": "id"},
                    content=body,
                )

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler), trust_env=False
            ) as client:
                result = await _request(
                    client, "http://gateway", self._record(stream=True), 0
                )
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error_code"], expected)

    async def test_strict_json_rejects_duplicate_keys_and_nonfinite_values(self):
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}'):
            with self.assertRaises(ValueError):
                _strict_json(raw)

    async def test_replay_waits_through_declared_zero_traffic_tail(self):
        record = self._record()
        record.update(
            request_id="window", trace_id="t", scenario_id="window", phase_id="active"
        )
        payload = {
            "id": "chatcmpl-id",
            "object": "chat.completion",
            "model": S,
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

        async def handler(_request):
            return httpx.Response(200, json=payload, headers={"x-request-id": "id"})

        started = asyncio.get_running_loop().time()
        rows = await replay_trace(
            [record],
            "http://gateway",
            duration_s=0.06,
            drain_timeout_s=1,
            transport=httpx.MockTransport(handler),
        )
        elapsed = asyncio.get_running_loop().time() - started
        self.assertGreaterEqual(elapsed, 0.055)
        self.assertEqual(rows[0]["status"], "success")
        self.assertIsNotNone(rows[0]["completion_offset_s"])

    async def test_trace_window_cancels_unfinished_requests_at_boundary(self):
        started = asyncio.Event()

        async def handler(_request):
            started.set()
            await asyncio.Event().wait()

        began = asyncio.get_running_loop().time()
        rows = await replay_trace(
            [self._record()], "http://gateway", duration_s=0.08, drain_timeout_s=0,
            transport=httpx.MockTransport(handler))
        self.assertTrue(started.is_set())
        self.assertLess(asyncio.get_running_loop().time() - began, 0.5)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "canceled")
        self.assertEqual(rows[0]["error_code"], "trace_window_exhausted")
        self.assertIsNone(rows[0]["completion_offset_s"])

    async def test_replay_interruption_stops_inflight_request(self):
        started, canceled = asyncio.Event(), asyncio.Event()
        submitted = []

        async def handler(request):
            submitted.append(request)
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                canceled.set()
                raise

        later = {**self._record(), "request_id": "later", "scheduled_offset_s": 5}
        task = asyncio.create_task(replay_trace(
            [{**self._record(), "cancel_after_s": 10}, later], "http://gateway", duration_s=10,
            transport=httpx.MockTransport(handler)))
        try:
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(canceled.is_set())
            self.assertEqual(len(submitted), 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_replay_publishes_completed_rows_before_interruption(self):
        payload = {
            "id": "chatcmpl-id",
            "object": "chat.completion",
            "model": S,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        async def handler(_request):
            return httpx.Response(200, json=payload, headers={"x-request-id": "id"})

        observed = []
        completed = asyncio.Event()

        def receive(row):
            observed.append(row)
            completed.set()

        task = asyncio.create_task(
            replay_trace(
                [self._record()],
                "http://gateway",
                duration_s=1,
                transport=httpx.MockTransport(handler),
                on_result=receive,
            )
        )
        await asyncio.wait_for(completed.wait(), 2)
        self.assertFalse(task.done())
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual([row["status"] for row in observed], ["success"])

    async def test_request_executor_parses_existing_sse_contract(self):
        async def handler(request):
            body = json.loads(request.content)
            model = body["model"]
            common = {
                "id": "chatcmpl-server-uuid",
                "object": "chat.completion.chunk",
                "model": model,
            }
            content = (
                f"data: {json.dumps({**common, 'choices': [{'index': 0, 'delta': {'content': 'ok'}, 'finish_reason': None}]})}\n\n"
                f"data: {json.dumps({**common, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]})}\n\n"
                f"data: {json.dumps({**common, 'choices': [], 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}})}\n\n"
                "data: [DONE]\n\n"
            )
            first = json.loads(content.split("\n\n", 1)[0][6:])
            first["prompt_token_ids"] = [11]
            content = (
                "data: " + json.dumps(first) + "\n\n" + content.split("\n\n", 1)[1]
            )
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream",
                    "x-request-id": "server-uuid",
                },
                content=content,
            )

        record = {
            "request_id": "request-1",
            "scenario_id": "test",
            "phase_id": "phase",
            "scheduled_offset_s": 0,
            "model": S,
            "model_revision": "pinned",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0,
            "top_p": 1,
            "stream": True,
            "request_timeout_s": 2,
            "actual_prompt_tokens": 1,
        }
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            result = await _request(client, "http://gateway", record, 0)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["request_id"], "request-1")
        self.assertEqual(result["server_request_id"], "server-uuid")
        self.assertEqual(result["model_revision"], "pinned")
        self.assertEqual(result["completion_tokens"], 1)
        self.assertIsNotNone(result["first_text_ms"])

    async def test_drain_timeout_records_canceled_requests(self):
        async def handler(request):
            await asyncio.sleep(1)
            return httpx.Response(200, json={"choices": []})

        record = {
            "request_id": "request-3",
            "scenario_id": "test",
            "phase_id": "phase",
            "scheduled_offset_s": 0,
            "model": S,
            "messages": [],
            "max_tokens": 1,
            "temperature": 0,
            "top_p": 1,
            "stream": False,
            "request_timeout_s": 2,
        }
        results = await replay_trace(
            records=[record],
            endpoint="http://gateway",
            drain_timeout_s=0.01,
            transport=httpx.MockTransport(handler),
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "canceled")

    async def test_stream_requires_done_and_matching_model(self):
        async def handler(request):
            wrong = {
                "id": "chatcmpl-r",
                "object": "chat.completion.chunk",
                "model": "other",
                "choices": [
                    {"index": 0, "delta": {"content": "x"}, "finish_reason": None}
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-request-id": "r"},
                content=(f"data: {json.dumps(wrong)}\n\n").encode(),
            )

        record = {
            "request_id": "request-2",
            "scenario_id": "test",
            "phase_id": "phase",
            "scheduled_offset_s": 0,
            "model": S,
            "messages": [],
            "max_tokens": 1,
            "temperature": 0,
            "top_p": 1,
            "stream": True,
            "request_timeout_s": 2,
            "actual_prompt_tokens": 1,
        }
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            result = await _request(client, "http://gateway", record, 0)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "model_mismatch")

        async def incomplete(request):
            chunk = {"id": "x", "model": S, "choices": [{"delta": {"content": "x"}}]}
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(f"data: {json.dumps(chunk)}\n\n").encode(),
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(incomplete), trust_env=False
        ) as client:
            result = await _request(client, "http://gateway", record, 0)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "request_identity_mismatch")


if __name__ == "__main__":
    unittest.main()
