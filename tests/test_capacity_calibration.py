import asyncio
import unittest

import httpx

from benchmarks.capacity_calibration import _response_summary, _step, validate_rates


class CapacityCalibrationTests(unittest.TestCase):
    def test_rate_validation_is_finite_bounded_and_requires_unique_rates(self):
        self.assertEqual(validate_rates([0.5, 1.0], 10), 15)
        for rates, duration in (([], 1), ([1, 1], 1), ([float("inf")], 1), ([101], 1000), ([0.1], 601)):
            with self.subTest(rates=rates, duration=duration), self.assertRaises(ValueError):
                validate_rates(rates, duration)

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
