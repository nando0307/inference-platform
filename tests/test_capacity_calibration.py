import asyncio
import itertools
import json
import math
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from benchmarks.capacity_calibration import (
    _response_summary, _step, _validated_completion, main, run_calibration,
    validate_rates, validate_request_budget,
)
from benchmarks.workload_generator.executor import _strict_json


SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def completion_body(model=SMALL_MODEL, *, request_id="request-1", prompt=1, output=1,
                    finish="stop", content="ready"):
    return {
        "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": output,
                  "total_tokens": prompt + output},
    }


def completion_response(model=SMALL_MODEL, **kwargs):
    request_id = kwargs.pop("request_id", "request-1")
    return httpx.Response(200, json=completion_body(model, request_id=request_id, **kwargs),
                          headers={"x-request-id": request_id})


def placement_metrics(worker_ids=("small-0", "large-0")):
    worker_models = {
        "small-0": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775",
                    "GPU-00000000-0000-0000-0000-000000000001"),
        "large-0": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                    "GPU-00000000-0000-0000-0000-000000000001"),
    }
    return {
        "placement": "D", "active_worker_ids": list(worker_ids),
        "models": {
            "Qwen/Qwen2.5-0.5B-Instruct": {"ready": 1},
            "Qwen/Qwen3-1.7B": {"ready": 1},
        },
        "workers": {
            worker_id: {"model": worker_models[worker_id][0], "revision": worker_models[worker_id][1],
                       "physical_gpu_uuid": worker_models[worker_id][2], "state": "ready"}
            for worker_id in worker_ids
        },
    }


class CapacityCalibrationTests(unittest.TestCase):
    def test_evidence_output_is_owner_only(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            output = Path(directory) / "nested" / "evidence.json"
            evidence = {"complete": True, "steps": [], "workload": {"messages": ["private prompt"]}}
            with patch("benchmarks.capacity_calibration.run_calibration", new_callable=AsyncMock,
                       return_value=evidence):
                self.assertEqual(main(["--url", "http://localhost", "--config", "configs/serving-d.json",
                                       "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--rate", "1",
                                       "--output", str(output)]), 0)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), evidence)
            self.assertFalse(Path(str(output) + ".partial.json").exists())

    def test_incomplete_collection_is_saved_as_partial_and_returns_failure(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            output = Path(directory) / "evidence.json"
            evidence = {"complete": False, "incomplete_reason": "interrupted", "steps": []}
            with patch("benchmarks.capacity_calibration.run_calibration", new_callable=AsyncMock,
                       return_value=evidence):
                self.assertEqual(main(["--url", "http://localhost", "--config", "configs/serving-d.json",
                                       "--model", SMALL_MODEL, "--rate", "1", "--output", str(output)]), 1)
            self.assertFalse(output.exists())
            partial = Path(str(output) + ".partial.json")
            self.assertEqual(json.loads(partial.read_text()), evidence)
            self.assertEqual(stat.S_IMODE(partial.stat().st_mode), 0o600)

    def test_existing_destination_is_never_removed_or_replaced(self):
        with tempfile.TemporaryDirectory(dir=".") as directory:
            output = Path(directory) / "evidence.json"
            output.write_text("keep me", encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(["--url", "http://localhost", "--config", "configs/serving-d.json",
                      "--model", SMALL_MODEL, "--rate", "1", "--output", str(output)])
            self.assertEqual(output.read_text(encoding="utf-8"), "keep me")

    def test_strict_completion_json_rejects_duplicate_keys_and_overflow(self):
        for raw in (b'{"model":"a","model":"b"}', b'{"usage":{"prompt_tokens":1e400}}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _strict_json(raw)

    def test_response_body_limit_accepts_exact_bound_and_rejects_one_byte_over(self):
        async def check(size):
            payload = completion_body()
            payload["padding"] = ""
            encoded = json.dumps(payload, separators=(",", ":")).encode()
            payload["padding"] = "x" * (size - len(encoded))
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.assertEqual(len(body), size)

            async def handler(_request):
                return httpx.Response(200, content=body, headers={
                    "content-type": "application/json", "x-request-id": "request-1",
                })

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                         timeout=None, trust_env=False) as client:
                return await _validated_completion(
                    client, "https://fixture.invalid/v1/chat/completions",
                    {"model": SMALL_MODEL}, model=SMALL_MODEL, max_tokens=2, timeout_s=1)

        status, usage, http_status, *_ = asyncio.run(check(1_048_576))
        self.assertEqual((status, http_status), ("success", 200))
        self.assertEqual(usage["completion_tokens"], 1)
        with self.assertRaisesRegex(ValueError, "oversized_response"):
            asyncio.run(check(1_048_577))

    def test_rate_validation_is_finite_bounded_and_requires_unique_rates(self):
        self.assertEqual(validate_rates([0.5, 1.0], 10), 15)
        for rates, duration in (([], 1), ([1, 1], 1), ([float("inf")], 1), ([101], 1000), ([0.1], 601), ([1e308], 600)):
            with self.subTest(rates=rates, duration=duration), self.assertRaises(ValueError):
                validate_rates(rates, duration)

    def test_integer_workload_bounds_before_any_traffic(self):
        async def run(max_tokens, max_pending):
            return await run_calibration(
                url="https://calibration.invalid", config_path="configs/serving-d.json",
                model="Qwen/Qwen2.5-0.5B-Instruct", rates=[1], duration_s=0.01,
                max_tokens=max_tokens, max_inflight=1, max_pending=max_pending, timeout_s=1,
                slo_ms=1000, messages=[{"role": "user", "content": "test"}],
            )

        async def step(max_tokens, max_pending):
            return await _step(
                None, "https://calibration.invalid", "test-model",
                [{"role": "user", "content": "test"}], max_tokens, 1, 0.01,
                max_inflight=1, max_pending=max_pending, timeout_s=1,
                slo_ms=1000, temperature=0, top_p=1,
            )

        for label, max_tokens, max_pending in (("max_tokens", 1.5, 1),
                                               ("max_pending", 1, 1.5),
                                               ("max_tokens", True, 1),
                                               ("max_pending", 1, 0)):
            with self.subTest(label=label, max_tokens=max_tokens, max_pending=max_pending):
                with self.assertRaisesRegex(ValueError, f"{label} must be a positive integer"):
                    asyncio.run(run(max_tokens, max_pending))
                with self.assertRaisesRegex(ValueError, f"{label} must be a positive integer"):
                    asyncio.run(step(max_tokens, max_pending))

    def test_warmups_count_toward_fixed_request_ceiling(self):
        self.assertEqual(validate_request_budget([1], 2, 3), 5)
        with self.assertRaisesRegex(ValueError, "including warmups"):
            validate_request_budget([100_000], 1, 1)

    def test_rejects_remote_http_before_sending_requests(self):
        async def run():
            with patch.dict("os.environ", {"INFERENCE_API_TOKEN": "test-secret"}):
                return await run_calibration(
                    url="http://calibration.example", config_path="configs/serving-d.json",
                    model="Qwen/Qwen2.5-0.5B-Instruct", rates=[0.1], duration_s=1,
                    max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                    slo_ms=1000, messages=[{"role": "user", "content": "test"}],
                )

        with self.assertRaisesRegex(ValueError, "must use HTTPS"):
            asyncio.run(run())

    def test_rejects_localhost_suffix_over_http(self):
        async def run():
            return await run_calibration(
                url="http://gateway.localhost", config_path="configs/serving-d.json",
                model="Qwen/Qwen2.5-0.5B-Instruct", rates=[1], duration_s=0.01,
                max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                slo_ms=1000, messages=[{"role": "user", "content": "test"}],
            )

        with self.assertRaisesRegex(ValueError, "must use HTTPS"):
            asyncio.run(run())

    def test_allows_literal_loopback_http(self):
        async def handler(request):
            if request.url.path == "/metrics":
                return httpx.Response(200, json=placement_metrics())
            if request.method == "POST":
                return completion_response()
            return httpx.Response(200, json={"status": "ready"})

        async def run(url):
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch("benchmarks.capacity_calibration.httpx.AsyncClient", return_value=client):
                return await run_calibration(
                    url=url, config_path="configs/serving-d.json",
                    model="Qwen/Qwen2.5-0.5B-Instruct", rates=[1], duration_s=0.01,
                    max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                    slo_ms=1000, messages=[{"role": "user", "content": "test"}], warmups=1,
                )

        for url in ("http://localhost", "http://127.0.0.1", "http://[::1]"):
            with self.subTest(url=url):
                self.assertTrue(asyncio.run(run(url))["complete"])

    def test_completed_collection_with_one_rejection_fails_calibration_acceptance(self):
        posts = 0

        async def handler(request):
            nonlocal posts
            if request.url.path == "/metrics":
                return httpx.Response(200, json=placement_metrics())
            if request.method == "GET":
                return httpx.Response(200, json={"status": "ready"})
            posts += 1
            if posts == 2:
                return httpx.Response(429, json={"error": {"code": "server_busy"}})
            return completion_response()

        async def run():
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch("benchmarks.capacity_calibration.httpx.AsyncClient", return_value=client):
                return await run_calibration(
                    url="https://calibration.invalid", config_path="configs/serving-d.json",
                    model=SMALL_MODEL, rates=[1], duration_s=0.01,
                    max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                    slo_ms=1000, messages=[{"role": "user", "content": "test"}], warmups=1,
                )

        result = asyncio.run(run())
        self.assertTrue(result["complete"])
        self.assertFalse(result["calibration_passed"])
        self.assertEqual(result["steps"][0]["summary"]["rejected"], 1)

    def test_non_429_http_responses_are_counted_as_failures(self):
        statuses = iter((429, 503))

        async def handler(_request):
            return httpx.Response(next(statuses), json={"error": {"code": "unavailable"}})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await _step(
                    client, "http://calibration.invalid", SMALL_MODEL,
                    [{"role": "user", "content": "test"}], 2, 2, 0.75,
                    max_inflight=1, max_pending=2, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )

        summary = asyncio.run(run())["summary"]
        self.assertEqual(summary["rejected"], 1)
        self.assertEqual(summary["failed"], 1)

    def test_rejects_url_credentials_before_sending_requests(self):
        async def run():
            return await run_calibration(
                url="http://operator:secret@calibration.invalid",
                config_path="configs/serving-d.json", model="Qwen/Qwen2.5-0.5B-Instruct",
                rates=[0.1], duration_s=1, max_tokens=2, max_inflight=1,
                max_pending=1, timeout_s=1, slo_ms=1000,
                messages=[{"role": "user", "content": "test"}],
            )

        with self.assertRaisesRegex(ValueError, "without credentials"):
            asyncio.run(run())

    def test_preflight_rejects_wrong_placement_without_measuring(self):
        posts = []

        async def handler(request):
            if request.url.path == "/metrics":
                metrics = placement_metrics()
                metrics["active_worker_ids"] = ["small-0", "large-1"]
                return httpx.Response(200, json=metrics)
            if request.method == "POST":
                posts.append(request)
            return httpx.Response(200, json={"status": "ready"})

        async def run():
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch("benchmarks.capacity_calibration.httpx.AsyncClient", return_value=client):
                return await run_calibration(
                        url="https://calibration.invalid", config_path="configs/serving-d.json",
                        model="Qwen/Qwen2.5-0.5B-Instruct", rates=[1], duration_s=1,
                        max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                        slo_ms=1000, messages=[{"role": "user", "content": "test"}],
                    )

        with self.assertRaisesRegex(ValueError, "placement does not match"):
            asyncio.run(run())
        self.assertEqual(posts, [])

    def test_step_snapshots_require_gateway_health_and_readiness(self):
        async def run(failed_snapshot, failed_path):
            snapshots = 0
            posts = 0

            async def handler(request):
                nonlocal snapshots, posts
                if request.url.path == "/health":
                    snapshots += 1
                if request.url.path == failed_path and snapshots == failed_snapshot:
                    return httpx.Response(503, json={"status": "not_ready"})
                if request.url.path == "/metrics":
                    return httpx.Response(200, json=placement_metrics())
                if request.method == "POST":
                    posts += 1
                    return completion_response()
                return httpx.Response(200, json={"status": "ready"})

            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch("benchmarks.capacity_calibration.httpx.AsyncClient", return_value=client):
                try:
                    await run_calibration(
                        url="https://calibration.invalid", config_path="configs/serving-d.json",
                        model="Qwen/Qwen2.5-0.5B-Instruct", rates=[1], duration_s=0.01,
                        max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                        slo_ms=1000, messages=[{"role": "user", "content": "test"}], warmups=1,
                    )
                finally:
                    self.assertEqual(posts, 1 if failed_snapshot == 2 else 2)

        for snapshot in (2, 3):
            for path in ("/health", "/ready"):
                with self.subTest(snapshot=snapshot, path=path), self.assertRaisesRegex(
                    ValueError, "health preflight failed" if path == "/health" else "not ready"
                ):
                    asyncio.run(run(snapshot, path))

    def test_warmup_transport_failure_is_a_calibration_error(self):
        posts = []

        async def handler(request):
            if request.url.path == "/metrics":
                return httpx.Response(200, json=placement_metrics())
            if request.method == "POST":
                posts.append(request)
                raise httpx.ReadTimeout("warmup timed out")
            return httpx.Response(200, json={"status": "ready"})

        async def run():
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch("benchmarks.capacity_calibration.httpx.AsyncClient", return_value=client):
                return await run_calibration(
                    url="https://calibration.invalid", config_path="configs/serving-d.json",
                    model="Qwen/Qwen2.5-0.5B-Instruct", rates=[1], duration_s=1,
                    max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                    slo_ms=1000, messages=[{"role": "user", "content": "test"}],
                )

        with self.assertRaisesRegex(ValueError, "Warmup request 1 failed validation or transport"):
            asyncio.run(run())
        self.assertEqual(len(posts), 1)

    def test_deadline_returns_completed_raw_samples_as_incomplete(self):
        posts = 0

        async def handler(request):
            nonlocal posts
            if request.url.path == "/metrics":
                return httpx.Response(200, json=placement_metrics())
            if request.method == "GET":
                return httpx.Response(200, json={"status": "ready"})
            posts += 1
            if posts == 4:
                await asyncio.Event().wait()
            return completion_response(prompt=1, output=1)

        async def run():
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch("benchmarks.capacity_calibration.httpx.AsyncClient", return_value=client):
                return await run_calibration(
                    url="https://calibration.invalid", config_path="configs/serving-d.json",
                    model="Qwen/Qwen2.5-0.5B-Instruct", rates=[50, 100], duration_s=0.02, run_timeout_s=0.15,
                    max_tokens=2, max_inflight=1, max_pending=1, timeout_s=1,
                    slo_ms=1000, messages=[{"role": "user", "content": "test"}], warmups=1,
                )

        result = asyncio.run(run())
        self.assertFalse(result["complete"])
        self.assertEqual(result["incomplete_reason"], "deadline_exceeded")
        self.assertEqual(len(result["steps"]), 2)
        self.assertTrue(result["steps"][0]["complete"])
        self.assertFalse(result["steps"][1]["complete"])
        self.assertEqual(len(result["warmups"]), 1)
        self.assertEqual(result["steps"][1]["summary"]["completed"], 1)
        self.assertEqual(result["steps"][1]["rows"][0]["prompt_tokens"], 1)

    def test_step_rejects_overflow_before_scheduling(self):
        async def run():
            return await _step(
                None, "http://calibration.invalid", "test-model",
                [{"role": "user", "content": "test"}], 2, 1e308, 600,
                max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                temperature=0, top_p=1,
            )

        with self.assertRaisesRegex(ValueError, "finite"):
            asyncio.run(run())

    def test_cancelled_step_stops_requests_during_offer_and_drain(self):
        async def run(rate, duration, max_pending, drain=False):
            started = asyncio.Event()
            active = 0

            async def handler(request):
                nonlocal active
                active += 1
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    active -= 1
                return httpx.Response(200)

            step_evidence = {}
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                step = asyncio.create_task(_step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, rate, duration,
                    max_inflight=1, max_pending=max_pending, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1, step=step_evidence,
                ))
                await asyncio.wait_for(started.wait(), 1)
                if drain:
                    await asyncio.sleep(duration + 0.02)
                step.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(step, 1)
                self.assertEqual(active, 0)
                self.assertFalse(step_evidence["complete"])
                self.assertEqual(len(step_evidence["rows"]), math.ceil(rate * duration) if drain else 1)
                self.assertTrue(all(row["status"] != "pending" for row in step_evidence["rows"]))
                if max_pending > 1:
                    self.assertEqual(sum(row["error_code"] == "cancelled_before_submission"
                                         for row in step_evidence["rows"]), 3)

        asyncio.run(run(2, 1, 1))
        asyncio.run(run(1, 0.1, 1, drain=True))
        asyncio.run(run(100, 0.04, 8, drain=True))

    def test_summary_separates_slo_goodput_and_generator_drops(self):
        rows = [
            {"status": "success", "e2e_ms": 80, "offered_to_completion_ms": 80,
             "scheduled_to_completion_ms": 80,
             "scheduled_offset_s": 0, "offered": True, "scheduling_delay_ms": 1,
             "completion_offset_s": 0.08, "submitted": True,
             "queue_wait_ms": 1, "prompt_tokens": 12, "completion_tokens": 5},
            {"status": "success", "e2e_ms": 120, "offered_to_completion_ms": 120,
             "scheduled_to_completion_ms": 120,
             "scheduled_offset_s": 0, "offered": True, "scheduling_delay_ms": 2,
             "completion_offset_s": 0.12, "submitted": True,
             "queue_wait_ms": 2, "prompt_tokens": 12, "completion_tokens": 5},
            {"status": "rejected", "e2e_ms": 3, "submitted": True,
             "offered": True, "scheduling_delay_ms": 3, "scheduled_offset_s": 0,
             "queue_wait_ms": 0, "prompt_tokens": None, "completion_tokens": None},
            {"status": "generator_dropped", "e2e_ms": None, "submitted": False,
             "offered": False, "scheduling_delay_ms": None, "scheduled_offset_s": 0,
             "completion_offset_s": None, "queue_wait_ms": None,
             "prompt_tokens": None, "completion_tokens": None},
        ]
        summary = _response_summary(rows, 1, 100)
        self.assertEqual((summary["scheduled"], summary["offered"], summary["completed"], summary["rejected"],
                          summary["generator_dropped"]), (4, 3, 2, 1, 1))
        self.assertEqual(summary["slo_goodput_rps"], 1)
        self.assertEqual(summary["prompt_tokens"], 24)
        self.assertEqual(summary["successful_output_tokens_per_second"], 10)
        self.assertEqual(summary["latency_ms"]["n"], 2)
        self.assertIn("p99", summary["latency_ms"])

    def test_slo_goodput_excludes_queue_wait_and_post_window_completions(self):
        rows = [
            {"status": "success", "e2e_ms": 80, "offered_to_completion_ms": 580,
             "scheduled_to_completion_ms": 800,
             "scheduled_offset_s": 0, "completion_offset_s": 0.8, "offered": True,
             "scheduling_delay_ms": 0, "submitted": True, "queue_wait_ms": 500,
             "prompt_tokens": 2, "completion_tokens": 2},
            {"status": "success", "e2e_ms": 900, "offered_to_completion_ms": 900,
             "scheduled_to_completion_ms": 900,
             "scheduled_offset_s": 0.5, "completion_offset_s": 1.1, "offered": True,
             "scheduling_delay_ms": 0, "submitted": True, "queue_wait_ms": 0,
             "prompt_tokens": 2, "completion_tokens": 2},
        ]
        summary = _response_summary(rows, 1, 100)
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["completed_during_window"], 1)
        self.assertEqual(summary["completed_during_drain"], 1)
        self.assertEqual(summary["completion_tokens_during_window"], 2)
        self.assertEqual(summary["completion_tokens_during_drain"], 2)
        self.assertEqual(summary["successful_output_tokens_per_second"], 2)
        self.assertEqual(summary["slo_goodput_rps"], 0)
        self.assertEqual(summary["goodput_fraction"], 0)
        expected_max = {"latency_ms": 80, "offered_to_completion_ms": 580,
                        "scheduled_to_completion_ms": 800}
        for name, maximum in expected_max.items():
            self.assertEqual(summary[name]["n"], 1)
            self.assertEqual(summary[name]["max"], maximum)

    def test_slo_includes_completion_exactly_at_the_configured_boundary(self):
        row = {"status": "success", "e2e_ms": 50, "offered_to_completion_ms": 90,
               "scheduled_to_completion_ms": 100, "scheduled_offset_s": 0,
               "offered": True, "scheduling_delay_ms": 10,
               "completion_offset_s": 0.1, "submitted": True, "queue_wait_ms": 5,
               "prompt_tokens": 2, "completion_tokens": 2}
        summary = _response_summary([row], 1, 100)
        self.assertEqual(summary["slo_goodput_rps"], 1)
        self.assertEqual(summary["latency_ms"]["n"], 1)

    def test_unhashable_finish_reason_is_recorded_without_stalling_queue(self):
        async def run(finish):
            async def handler(_request):
                return completion_response("test-model", finish=finish)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await _step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, 100, 0.02,
                    max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )

        for finish in ([], {}):
            with self.subTest(finish=finish):
                rows = asyncio.run(asyncio.wait_for(run(finish), 1))["rows"]
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(row["status"] == "error" for row in rows))
                self.assertTrue(all(row["error_code"] == "invalid_finish_reason" for row in rows))

    def test_malformed_usage_is_recorded_without_stalling_queue(self):
        async def handler(request):
            return httpx.Response(200, json={"model": "test-model", "usage": None},
                                  headers={"x-request-id": "bad"})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await _step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, 100, 0.02,
                    max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )

        rows = asyncio.run(asyncio.wait_for(run(), 1))["rows"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["status"] == "error" for row in rows))

    def test_real_http_200_error_object_and_wrong_model_never_count_as_success(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", "0")))
                body = json.dumps({
                    "id": "chatcmpl-forged", "object": "chat.completion", "model": "other-model",
                    "error": {"message": "worker failed"},
                    "usage": {"prompt_tokens": 1, "completion_tokens": 999, "total_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.send_header("x-request-id", "server-generated")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def run():
            async with httpx.AsyncClient(timeout=None, trust_env=False) as client:
                return await _step(
                    client, f"http://127.0.0.1:{server.server_port}", "test-model",
                    [{"role": "user", "content": "test"}], 2, 1, 0.01,
                    max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )

        try:
            result = asyncio.run(run())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertEqual(result["summary"]["completed"], 0)
        self.assertEqual(result["summary"]["failed"], 1)
        self.assertEqual(result["rows"][0]["status"], "error")

    def test_non_object_response_is_recorded_without_stalling_queue(self):
        async def run(payload):
            async def handler(request):
                return httpx.Response(200, json=payload)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await _step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, 100, 0.02,
                    max_inflight=1, max_pending=2, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )

        for payload in ([], None):
            with self.subTest(payload=payload):
                result = asyncio.run(asyncio.wait_for(run(payload), 1))
                self.assertEqual(result["summary"]["offered"], 2)
                self.assertEqual(result["summary"]["failed"], 2)
                self.assertTrue(all(row["status"] == "error" for row in result["rows"]))

    def test_inflight_is_bounded_before_worker_creation(self):
        async def run():
            return await _step(
                None, "http://calibration.invalid", "test-model",
                [{"role": "user", "content": "test"}], 2, 1, 1,
                max_inflight=100_000_000, max_pending=1, timeout_s=1, slo_ms=1000,
                temperature=0, top_p=1,
            )

        with self.assertRaisesRegex(ValueError, "max_inflight"):
            asyncio.run(run())

    def test_open_loop_step_bounds_pending_queue_and_records_drops(self):
        async def handler(request):
            await asyncio.sleep(0.03)
            return completion_response("test-model", prompt=1, output=2)

        async def run():
            transport = httpx.MockTransport(handler)
            limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
            async with httpx.AsyncClient(transport=transport, limits=limits) as client:
                return await _step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, 100, 0.1,
                    max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )

        result = asyncio.run(run())
        summary = result["summary"]
        self.assertEqual(summary["offered"], 10)
        self.assertLess(summary["submitted"], summary["offered"])
        self.assertGreater(summary["generator_dropped"], 0)
        self.assertEqual(len(result["rows"]), 10)
        self.assertTrue(all(row["status"] in {"success", "generator_dropped"}
                            for row in result["rows"]))
        self.assertEqual(result["rows"][1]["scheduled_offset_s"], 0.01)
        self.assertGreaterEqual(result["rows"][1]["offered_at"], 0.01)
        self.assertTrue(result["complete"])

    def test_overdue_offers_yield_to_workers(self):
        async def handler(request):
            return completion_response("test-model")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with patch("benchmarks.capacity_calibration.perf_counter",
                           side_effect=itertools.chain([0], itertools.repeat(0.05))):
                    return await _step(
                        client, "http://localhost", "test-model", [{"role": "user", "content": "test"}],
                        2, 100, 0.1, max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                        temperature=0, top_p=1,
                    )

        result = asyncio.run(run())
        self.assertEqual(result["summary"]["offered"], 10)
        self.assertGreater(sum(row["submitted"] for row in result["rows"][:6]), 2)

    def test_late_offers_do_not_send_after_window(self):
        posts = []

        async def handler(request):
            posts.append(request)
            return completion_response("test-model")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with patch("benchmarks.capacity_calibration.perf_counter",
                           side_effect=itertools.chain([0, 0, 0], itertools.repeat(0.06))):
                    return await _step(
                        client, "http://localhost", "test-model", [{"role": "user", "content": "test"}],
                        2, 100, 0.04, max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                        temperature=0, top_p=1,
                    )

        result = asyncio.run(run())
        self.assertEqual(result["summary"]["scheduled"], 4)
        self.assertEqual(result["summary"]["offered"], 1)
        self.assertEqual(result["summary"]["generator_dropped"], 3)
        self.assertEqual(result["summary"]["submitted"], 1)
        self.assertEqual(len(posts), 1)

    def test_step_observes_full_window_after_last_offer(self):
        async def handler(request):
            return completion_response("test-model")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                started = asyncio.get_running_loop().time()
                result = await _step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, 10, 0.2,
                    max_inflight=1, max_pending=2, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                )
                elapsed = asyncio.get_running_loop().time() - started
                return result, elapsed

        result, elapsed = asyncio.run(run())
        self.assertTrue(result["complete"])
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertEqual(result["summary"]["measurement_seconds"], 0.2)


if __name__ == "__main__":
    unittest.main()
