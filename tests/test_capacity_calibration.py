import asyncio
import unittest

import httpx

from benchmarks.capacity_calibration import _response_summary, _step, run_calibration, validate_rates


class CapacityCalibrationTests(unittest.TestCase):
    def test_rate_validation_is_finite_bounded_and_requires_unique_rates(self):
        self.assertEqual(validate_rates([0.5, 1.0], 10), 15)
        for rates, duration in (([], 1), ([1, 1], 1), ([float("inf")], 1), ([101], 1000), ([0.1], 601), ([1e308], 600)):
            with self.subTest(rates=rates, duration=duration), self.assertRaises(ValueError):
                validate_rates(rates, duration)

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
        async def run(rate, duration):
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

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                step = asyncio.create_task(_step(
                    client, "http://calibration.invalid", "test-model",
                    [{"role": "user", "content": "test"}], 2, rate, duration,
                    max_inflight=1, max_pending=1, timeout_s=1, slo_ms=1000,
                    temperature=0, top_p=1,
                ))
                await asyncio.wait_for(started.wait(), 1)
                step.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(step, 1)
                self.assertEqual(active, 0)

        asyncio.run(run(2, 1))
        asyncio.run(run(1, 0.1))

    def test_summary_separates_slo_goodput_and_generator_drops(self):
        rows = [
            {"status": "success", "e2e_ms": 80, "submitted": True,
             "queue_wait_ms": 1, "prompt_tokens": 12, "completion_tokens": 5},
            {"status": "success", "e2e_ms": 120, "submitted": True,
             "queue_wait_ms": 2, "prompt_tokens": 12, "completion_tokens": 5},
            {"status": "rejected", "e2e_ms": 3, "submitted": True,
             "queue_wait_ms": 0, "prompt_tokens": None, "completion_tokens": None},
            {"status": "generator_dropped", "e2e_ms": None, "submitted": False,
             "queue_wait_ms": None, "prompt_tokens": None, "completion_tokens": None},
        ]
        summary = _response_summary(rows, 1, 100)
        self.assertEqual((summary["offered"], summary["completed"], summary["rejected"],
                          summary["generator_dropped"]), (4, 2, 1, 1))
        self.assertEqual(summary["slo_goodput_rps"], 1)
        self.assertEqual(summary["prompt_tokens"], 24)

    def test_open_loop_step_bounds_pending_queue_and_records_drops(self):
        async def handler(request):
            await asyncio.sleep(0.03)
            return httpx.Response(200, json={
                "model": "test-model",
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            })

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


if __name__ == "__main__":
    unittest.main()
