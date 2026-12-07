import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from benchmarks.workload_generator.gateway_compare import (
    _summary,
    compare_gateway_pairs,
    main as compare_main,
)
from benchmarks.workload_generator.trace import write_trace

SMALL = "Qwen/Qwen2.5-0.5B-Instruct"


class GatewayComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gateway-compare-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.trace_path = root / "trace.jsonl"
        self.records = [
            {
                "trace_schema_version": 1,
                "trace_id": "t",
                "request_id": "active-json",
                "scenario_id": "fixture",
                "phase_id": "active",
                "scheduled_offset_s": 1.0,
                "model": SMALL,
                "model_revision": "rev",
                "stream": False,
                "max_tokens": 2,
            },
            {
                "trace_schema_version": 1,
                "trace_id": "t",
                "request_id": "active-sse",
                "scenario_id": "fixture",
                "phase_id": "active",
                "scheduled_offset_s": 2.0,
                "model": SMALL,
                "model_revision": "rev",
                "stream": True,
                "max_tokens": 2,
            },
            {
                "trace_schema_version": 1,
                "trace_id": "t",
                "request_id": "drain-json",
                "scenario_id": "fixture",
                "phase_id": "drain",
                "scheduled_offset_s": 3.0,
                "model": SMALL,
                "model_revision": "rev",
                "stream": False,
                "max_tokens": 2,
            },
        ]
        self.meta = {
            "trace_schema_version": 1,
            "trace_id": "t",
            "scenario_id": "fixture",
            "seed": 7,
            "duration_s": 4.0,
            "active_observation_end_s": 3.0,
            "phases": [
                {"id": "active", "start_s": 0, "end_s": 3, "rate_rps": 1},
                {"id": "drain", "start_s": 3, "end_s": 4, "rate_rps": 0},
            ],
            "request_count": 3,
            "models": {SMALL: {"id": SMALL, "revision": "rev"}},
        }
        write_trace(self.records, self.meta, self.trace_path)
        self.python_paths, self.rust_paths = [], []
        self.results = {
            "active-json": self._result(self.records[0], 100, stream=False),
            "active-sse": self._result(self.records[1], 200, stream=True),
            "drain-json": self._result(self.records[2], 300, stream=False),
        }
        for pair in (1, 2, 3):
            for side in ("python", "rust"):
                path = root / f"{side}-{pair}.jsonl"
                results = []
                for request_id, row in self.results.items():
                    item = dict(row)
                    item["completion_ms"] += 100 if side == "rust" else 0
                    item["completion_offset_s"] = (
                        item["actual_submit_offset_s"] + item["completion_ms"] / 1000
                    )
                    item["first_text_ms"] = (
                        item["completion_ms"] / 2 if item["stream"] else None
                    )
                    item["first_text_offset_s"] = (
                        item["actual_submit_offset_s"] + item["first_text_ms"] / 1000
                        if item["stream"]
                        else None
                    )
                    results.append(item)
                self._write_run(path, results, side, pair)
                (self.python_paths if side == "python" else self.rust_paths).append(
                    path
                )

    def _result(self, record, latency, *, stream):
        return {
            "result_schema_version": 2,
            "request_id": record["request_id"],
            "trace_id": "t",
            "scenario_id": "fixture",
            "phase_id": record["phase_id"],
            "model": SMALL,
            "model_revision": "rev",
            "stream": stream,
            "scheduled_offset_s": record["scheduled_offset_s"],
            "scheduled_arrival_offset_s": record["scheduled_offset_s"],
            "actual_submit_offset_s": record["scheduled_offset_s"] + 0.01,
            "scheduling_delay_ms": 10,
            "status": "success",
            "http_status": 200,
            "error_code": None,
            "completion_ms": latency,
            "completion_offset_s": record["scheduled_offset_s"] + 0.01 + latency / 1000,
            "first_text_ms": 50 if stream else None,
            "first_text_offset_s": record["scheduled_offset_s"] + 0.06
            if stream
            else None,
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "total_tokens": 3,
        }

    def _write_run(
        self,
        path,
        rows,
        side,
        pair,
        *,
        limited=False,
        complete=True,
        config_hash="d" * 64,
    ):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        trace_meta_path = self.trace_path.with_suffix(".meta.json")
        order_seconds = {
            ("python", 1): 0,
            ("rust", 1): 1,
            ("rust", 2): 2,
            ("python", 2): 3,
            ("python", 3): 4,
            ("rust", 3): 5,
        }
        snapshot = {
            "health": {"status_code": 200, "body": {"status": "alive"}},
            "ready": {"status_code": 200, "body": {"ready": True}},
            "metrics": {
                "status_code": 200,
                "body": {
                    "models": {SMALL: {"ready": 1}},
                    "workers": {"small-0": {"state": "ready"}},
                },
            },
        }
        metadata = {
            "schema_version": 1,
            "implementation": side,
            "pair_number": pair,
            "source_commit": "a" * 40,
            "trace_id": "t",
            "trace_sha256": hashlib.sha256(self.trace_path.read_bytes()).hexdigest(),
            "trace_metadata_sha256": hashlib.sha256(
                trace_meta_path.read_bytes()
            ).hexdigest(),
            "serving_config_sha256": config_hash,
            "declared_model_revisions": {SMALL: "rev"},
            "serving_config_model_revisions": {SMALL: "rev"},
            "started_at": (
                datetime(2026, 12, 5, tzinfo=timezone.utc)
                + timedelta(seconds=order_seconds[(side, pair)])
            ).isoformat(),
            "replay_settings": {
                "max_inflight": 4,
                "max_connections": 4,
                "time_scale": 1,
                "drain_timeout_s": 10,
                "duration_s": 4,
            },
            "rust_release_binary_sha256": "b" * 64 if side == "rust" else None,
            "server_runtime_manifest": {
                "worker": {"python": "3.12", "torch": "fixture", "vllm": "fixture"},
                "hardware": {"kind": "cpu-fixture", "devices": []},
                "gateway": {
                    side: (
                        {"rustc": "fixture", "release_binary_sha256": "b" * 64}
                        if side == "rust"
                        else {
                            "python": "3.12",
                            "fastapi": "fixture",
                            "uvicorn": "fixture",
                        }
                    )
                },
            },
            "server_runtime_manifest_sha256": "c" * 64,
            "worker_identity_sources": {
                "reported_by_gateway_metrics": {
                    "small-0": {
                        "host": "local",
                        "physical_gpu_uuid": "fixture-gpu",
                        "cuda_device": 0,
                    }
                }
            },
            "full_observation_window": True,
            "replay_elapsed_s": 4.0,
            "post_ownership_clear": True,
            "observed_runtime": {
                "platform": "fixture",
                "architecture": "cpu",
                "python": "3.12",
                "rustc": None,
                "packages": {
                    "httpx": "fixture",
                    "fastapi": None,
                    "uvicorn": None,
                    "torch": None,
                    "vllm": None,
                },
            },
            "endpoint_snapshots": {
                "pre": snapshot,
                "post": snapshot,
                "pre_ready": True,
                "post_ready": True,
                "post_ownership_clear": True,
                "warmups": [
                    {"model": SMALL, "status": "success", "http_status": 200}
                    for _ in range(3)
                ],
            },
            "client_limited": limited,
            "complete": complete,
            "status": "complete" if complete else "incomplete",
            "incomplete_reason": "client_limited" if limited else None,
        }
        path.with_suffix(".run.json").write_text(json.dumps(metadata))

    def _report(self):
        return compare_gateway_pairs(
            self.trace_path, self.python_paths, self.rust_paths
        )

    def test_three_pair_comparison_reports_latency_streaming_goodput_and_drain(self):
        report = self._report()
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        self.assertIsNone(report["winner"])
        groups = report["pairs"][0]["groups"]
        combined = next(
            row
            for row in groups
            if row["phase_id"] == "all" and row["traffic"] == "all"
        )
        self.assertEqual(
            combined["rust_minus_python"]["completion_latency_ms"]["p50"], 100
        )
        self.assertEqual(
            combined["python"]["active_slo_goodput"][
                "completed_within_slo_before_boundary"
            ],
            2,
        )
        self.assertEqual(combined["python"]["drain_period_successes"], 1)
        sse = next(
            row
            for row in groups
            if row["phase_id"] == "active" and row["traffic"] == "sse"
        )
        self.assertEqual(sse["python"]["streamed_first_text_latency_ms"]["n"], 1)
        self.assertIsNone(
            next(row for row in groups if row["traffic"] == "json")["python"][
                "streamed_first_text_latency_ms"
            ]["p50"]
        )

    def test_phase_rates_exclude_completions_after_phase_end(self):
        self.records[1]["scheduled_offset_s"] = 1.4
        self.meta["phases"][0]["end_s"] = 1.5
        self.meta["phases"].insert(
            1, {"id": "later", "start_s": 1.5, "end_s": 3, "rate_rps": 0}
        )
        write_trace(self.records, self.meta, self.trace_path)
        for pair in (1, 2, 3):
            for side, paths in (
                ("python", self.python_paths),
                ("rust", self.rust_paths),
            ):
                path = paths[pair - 1]
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                crossing = rows[1]
                crossing["scheduled_offset_s"] = 1.4
                crossing["scheduled_arrival_offset_s"] = 1.4
                crossing["actual_submit_offset_s"] = 1.41
                crossing["completion_offset_s"] = (
                    1.41 + crossing["completion_ms"] / 1000
                )
                crossing["first_text_offset_s"] = (
                    1.41 + crossing["first_text_ms"] / 1000
                )
                self._write_run(path, rows, side, pair)
        report = self._report()
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        groups = report["pairs"][0]["groups"]
        phase = next(
            row
            for row in groups
            if row["phase_id"] == "active" and row["traffic"] == "combined"
        )
        all_phase = next(
            row
            for row in groups
            if row["phase_id"] == "all" and row["traffic"] == "all"
        )
        sse = next(
            row
            for row in groups
            if row["phase_id"] == "active" and row["traffic"] == "sse"
        )
        self.assertEqual(
            phase["python"]["active_slo_goodput"][
                "completed_within_slo_before_boundary"
            ],
            1,
        )
        self.assertAlmostEqual(
            phase["python"]["active_output_tokens_per_second"], 2 / 1.5
        )
        self.assertEqual(
            sse["python"]["active_slo_goodput"]["completed_within_slo_before_boundary"],
            0,
        )
        self.assertIsNone(sse["python"]["active_output_tokens_per_second"])
        self.assertEqual(
            all_phase["python"]["active_slo_goodput"][
                "completed_within_slo_before_boundary"
            ],
            2,
        )
        self.assertAlmostEqual(
            all_phase["python"]["active_output_tokens_per_second"], 4 / 3
        )

    def test_aggregate_token_rate_deltas_use_matched_active_and_drain_windows(self):
        path = self.rust_paths[0]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in (rows[0], rows[2]):
            row["completion_tokens"] = 1
            row["total_tokens"] = 2
        self._write_run(path, rows, "rust", 1)
        report = self._report()
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        group = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "all" and row["traffic"] == "all"
        )
        self.assertAlmostEqual(
            group["rust_minus_python"]["active_output_tokens_per_second"], -1 / 3
        )
        self.assertEqual(
            group["rust_minus_python"]["drain_period_output_tokens_per_second"], -1
        )
        active = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "active" and row["traffic"] == "combined"
        )
        self.assertAlmostEqual(
            active["rust_minus_python"]["active_output_tokens_per_second"], -1 / 3
        )
        self.assertIsNone(
            active["rust_minus_python"]["drain_period_output_tokens_per_second"]
        )

    def test_empty_runtime_versions_make_all_six_runs_ineligible(self):
        files = {
            path.with_suffix(".run.json"): path.with_suffix(".run.json").read_bytes()
            for path in self.python_paths + self.rust_paths
        }
        for field in ("worker", "gateway"):
            with self.subTest(field=field):
                for path, original in files.items():
                    metadata = json.loads(original)
                    if field == "worker":
                        metadata["server_runtime_manifest"]["worker"] = {}
                    else:
                        metadata["server_runtime_manifest"]["gateway"][
                            metadata["implementation"]
                        ] = {}
                    path.write_text(json.dumps(metadata))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertEqual(
                    sum(
                        "runtime_versions_incomplete" in reason
                        for reason in report["eligibility_reasons"]
                    ),
                    6,
                )
                self.assertEqual(len(report["pairs"][0]["python"]["raw_rows"]), 3)
        for path, original in files.items():
            path.write_bytes(original)
        self.assertTrue(self._report()["comparison_eligible"])

    def test_warmups_require_validated_http_success(self):
        run = self.rust_paths[0].with_suffix(".run.json")
        original = json.loads(run.read_text())
        for status, http_status in (("success", 503), ("error", 200)):
            with self.subTest(status=status, http_status=http_status):
                metadata = json.loads(json.dumps(original))
                metadata["endpoint_snapshots"]["warmups"][0].update(
                    status=status, http_status=http_status
                )
                run.write_text(json.dumps(metadata))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(
                        "warmup_metadata_invalid" in reason
                        for reason in report["eligibility_reasons"]
                    )
                )
                self.assertEqual(
                    report["pairs"][0]["rust"]["metadata"]["endpoint_snapshots"][
                        "warmups"
                    ][0]["http_status"],
                    http_status,
                )
        run.write_text(json.dumps(original))
        self.assertTrue(self._report()["comparison_eligible"])

    def test_replay_settings_require_positive_client_limits_and_drain_timeout(self):
        paths = self.python_paths + self.rust_paths
        originals = {
            path.with_suffix(".run.json"): path.with_suffix(".run.json").read_bytes()
            for path in paths
        }
        for field, value in (
            ("max_inflight", None),
            ("max_connections", None),
            ("drain_timeout_s", None),
            ("max_inflight", 0),
            ("max_connections", True),
            ("drain_timeout_s", 0),
        ):
            with self.subTest(field=field, value=value):
                for path, content in originals.items():
                    metadata = json.loads(content)
                    if value is None:
                        del metadata["replay_settings"][field]
                    else:
                        metadata["replay_settings"][field] = value
                    path.write_text(json.dumps(metadata))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(
                        "replay_settings_missing_or_invalid" in reason
                        for reason in report["eligibility_reasons"]
                    )
                )
                self.assertEqual(len(report["pairs"][0]["rust"]["raw_rows"]), 3)
        for path, content in originals.items():
            path.write_bytes(content)
        self.assertTrue(self._report()["comparison_eligible"])

    def test_success_with_error_code_is_not_counted_as_success(self):
        path = self.rust_paths[0]
        original = [json.loads(line) for line in path.read_text().splitlines()]
        for error_code in ("invalid_usage", "missing"):
            with self.subTest(error_code=error_code):
                rows = [dict(row) for row in original]
                if error_code == "missing":
                    del rows[0]["error_code"]
                else:
                    rows[0]["error_code"] = error_code
                self._write_run(path, rows, "rust", 1)
                report = self._report()
                group = next(
                    row
                    for row in report["pairs"][0]["groups"]
                    if row["phase_id"] == "active" and row["traffic"] == "json"
                )
                self.assertFalse(report["comparison_eligible"])
                self.assertEqual(group["rust"]["outcomes"]["invalid_result"], 1)
                self.assertEqual(group["rust"]["completion_latency_ms"]["n"], 0)
                self.assertIsNone(
                    group["rust"]["active_slo_goodput"]["requests_per_second"]
                )
                self.assertEqual(
                    report["pairs"][0]["rust"]["raw_rows"][0].get("error_code"),
                    None if error_code == "missing" else error_code,
                )

    def test_complete_runs_require_snapshot_and_runtime_evidence(self):
        run = self.rust_paths[0].with_suffix(".run.json")
        original = json.loads(run.read_text())
        for phase in ("pre", "post"):
            for endpoint in ("health", "ready", "metrics"):
                with self.subTest(phase=phase, endpoint=endpoint):
                    metadata = json.loads(json.dumps(original))
                    del metadata["endpoint_snapshots"][phase][endpoint]
                    run.write_text(json.dumps(metadata))
                    report = self._report()
                    self.assertFalse(report["comparison_eligible"])
                    self.assertTrue(
                        any(
                            f"{phase}_{endpoint}_snapshot_missing_or_invalid" in reason
                            for reason in report["eligibility_reasons"]
                        )
                    )
                    self.assertEqual(len(report["pairs"][0]["rust"]["raw_rows"]), 3)
        for field in ("observed_runtime", "packages"):
            with self.subTest(field=field):
                metadata = json.loads(json.dumps(original))
                if field == "packages":
                    del metadata["observed_runtime"][field]
                else:
                    del metadata[field]
                run.write_text(json.dumps(metadata))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(
                        "observed_runtime_missing_or_invalid" in reason
                        for reason in report["eligibility_reasons"]
                    )
                )
        run.write_text(json.dumps(original))
        self.assertTrue(self._report()["comparison_eligible"])

    def test_nonfinite_artifacts_still_write_ineligible_report(self):
        trace_meta = self.trace_path.with_suffix(".meta.json")
        run = self.rust_paths[0]
        run_meta = run.with_suffix(".run.json")
        originals = {
            path: path.read_bytes()
            for path in (self.trace_path, trace_meta, run, run_meta)
        }
        for kind, path in (
            ("trace_metadata", trace_meta),
            ("trace_row", self.trace_path),
            ("run_metadata", run_meta),
            ("result_row", run),
        ):
            with self.subTest(kind=kind):
                for target, content in originals.items():
                    target.write_bytes(content)
                if kind.endswith("metadata"):
                    value = json.loads(path.read_text())
                    value["duration_s" if kind == "trace_metadata" else "extra"] = (
                        float("nan")
                    )
                    path.write_text(json.dumps(value))
                else:
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    rows[0]["extra"] = float("inf")
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                output = self.trace_path.parent / f"nonfinite-{kind}.json"
                self.assertEqual(
                    compare_main(
                        [
                            "--trace",
                            str(self.trace_path),
                            "--python",
                            *(str(path) for path in self.python_paths),
                            "--rust",
                            *(str(path) for path in self.rust_paths),
                            "--output",
                            str(output),
                        ]
                    ),
                    2,
                )
                report = json.loads(output.read_text())
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(
                        "nonfinite_artifact" in reason
                        for reason in report["eligibility_reasons"]
                    )
                )
                self.assertEqual(len(report["pairs"][0]["rust"]["raw_rows"]), 3)

    def test_client_limited_and_incomplete_runs_remain_diagnostic_but_ineligible(self):
        run = self.rust_paths[0]
        rows = [
            row
            for request_id, row in self.results.items()
            if request_id != "drain-json"
        ]
        self._write_run(run, rows, "rust", 1, limited=True, complete=False)
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(
            any("client_limited" in reason for reason in report["eligibility_reasons"])
        )
        self.assertTrue(
            any(
                "missing_request_results" in reason
                for reason in report["eligibility_reasons"]
            )
        )
        all_group = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "all" and row["traffic"] == "all"
        )
        self.assertEqual(all_group["rust"]["outcomes"]["missing"], 1)
        self.assertEqual(all_group["rust"]["completion_latency_ms"]["n"], 2)
        self.assertIsNone(
            all_group["rust"]["active_slo_goodput"][
                "completed_within_slo_before_boundary"
            ]
        )
        self.assertIsNone(
            all_group["rust"]["active_slo_goodput"]["requests_per_second"]
        )
        self.assertIsNone(all_group["rust"]["active_output_tokens_per_second"])
        self.assertIsNone(all_group["rust"]["drain_period_output_tokens_per_second"])
        self.assertIsNone(all_group["rust"]["completed_after_observation_window"])
        self.assertIsNone(
            all_group["rust_minus_python"]["active_slo_goodput_requests_per_second"]
        )
        self.assertIsNone(
            all_group["rust_minus_python"]["active_output_tokens_per_second"]
        )
        self.assertIsNone(
            all_group["rust_minus_python"]["drain_period_output_tokens_per_second"]
        )
        self.assertIsNotNone(
            all_group["python"]["active_slo_goodput"]["requests_per_second"]
        )
        active = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "active" and row["traffic"] == "combined"
        )
        self.assertIsNone(active["rust"]["active_slo_goodput"]["requests_per_second"])

    def test_interrupted_empty_run_keeps_goodput_unavailable(self):
        run = self.rust_paths[0]
        self._write_run(run, [], "rust", 1, complete=False)
        metadata_path = run.with_suffix(".run.json")
        metadata = json.loads(metadata_path.read_text())
        metadata["incomplete_reason"] = "interrupted"
        metadata_path.write_text(json.dumps(metadata))
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        all_group = next(
            row for row in report["pairs"][0]["groups"] if row["phase_id"] == "all"
        )
        self.assertEqual(all_group["rust"]["outcomes"]["missing"], 3)
        self.assertIsNone(
            all_group["rust"]["active_slo_goodput"][
                "completed_within_slo_before_boundary"
            ]
        )
        self.assertIsNone(
            all_group["rust"]["active_slo_goodput"]["requests_per_second"]
        )
        self.assertIsNone(all_group["rust"]["drain_period_successes"])
        self.assertIsNone(all_group["rust"]["verified_output_tokens_in_run"])
        self.assertIsNone(
            all_group["rust_minus_python"]["active_slo_goodput_requests_per_second"]
        )

    def test_observed_errors_are_counted_and_not_used_for_throughput(self):
        path = self.rust_paths[0]
        rows = [dict(row) for row in self.results.values()]
        rows[0].update(
            status="error",
            error_code="upstream_failed",
            completion_ms=None,
            completion_offset_s=None,
            completion_tokens=None,
        )
        self._write_run(path, rows, "rust", 1)
        report = self._report()
        json_group = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "active" and row["traffic"] == "json"
        )
        self.assertEqual(json_group["rust"]["outcomes"]["error"], 1)
        self.assertEqual(json_group["rust"]["completion_latency_ms"]["n"], 0)

    def test_mismatched_request_identity_is_not_counted_as_success(self):
        path = self.rust_paths[0]
        rows = [dict(row) for row in self.results.values()]
        rows[0]["model"] = "unexpected-model"
        self._write_run(path, rows, "rust", 1)
        report = self._report()
        json_group = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "active" and row["traffic"] == "json"
        )
        self.assertFalse(report["comparison_eligible"])
        self.assertEqual(json_group["rust"]["outcomes"]["invalid_result"], 1)
        self.assertEqual(json_group["rust"]["completion_latency_ms"]["n"], 0)

    def test_first_text_observation_survives_later_stream_failure(self):
        path = self.rust_paths[0]
        rows = [dict(row) for row in self.results.values()]
        rows[1].update(
            status="error",
            error_code="invalid_terminal",
            completion_ms=None,
            completion_offset_s=None,
            completion_tokens=None,
            first_text_ms=45,
            first_text_offset_s=rows[1]["actual_submit_offset_s"] + 0.045,
        )
        self._write_run(path, rows, "rust", 1)
        report = self._report()
        sse_group = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "active" and row["traffic"] == "sse"
        )
        self.assertEqual(sse_group["rust"]["outcomes"]["error"], 1)
        self.assertEqual(sse_group["rust"]["streamed_first_text_latency_ms"]["n"], 1)
        self.assertEqual(sse_group["rust"]["completion_latency_ms"]["n"], 0)

    def test_contradictory_results_remain_diagnostic_not_eligible(self):
        path = self.rust_paths[0]
        original = [json.loads(line) for line in path.read_text().splitlines()]
        for field, value in (
            ("completion_ms", 5000),
            ("scheduled_arrival_offset_s", 2),
            ("scheduling_delay_ms", 200),
            ("stream", True),
            ("prompt_tokens", 4),
            ("completion_tokens", 3),
            ("http_status", 500),
            ("result_schema_version", 1),
        ):
            with self.subTest(field=field):
                rows = [dict(row) for row in original]
                rows[0][field] = value
                self._write_run(path, rows, "rust", 1)
                report = self._report()
                group = next(
                    row
                    for row in report["pairs"][0]["groups"]
                    if row["phase_id"] == "active" and row["traffic"] == "json"
                )
                self.assertFalse(report["comparison_eligible"])
                self.assertEqual(group["rust"]["outcomes"]["invalid_result"], 1)
                self.assertEqual(group["rust"]["completion_latency_ms"]["n"], 0)
                self.assertEqual(group["rust"]["scheduling_delay_ms"]["n"], 0)
                self.assertEqual(
                    report["pairs"][0]["rust"]["raw_rows"][0][field], value
                )
        rows = [dict(row) for row in original]
        rows[1].update(
            status="error",
            completion_ms=None,
            completion_offset_s=None,
            first_text_offset_s=rows[1]["first_text_offset_s"] + 1,
        )
        self._write_run(path, rows, "rust", 1)
        report = self._report()
        sse = next(
            row
            for row in report["pairs"][0]["groups"]
            if row["phase_id"] == "active" and row["traffic"] == "sse"
        )
        self.assertFalse(report["comparison_eligible"])
        self.assertEqual(sse["rust"]["outcomes"]["invalid_result"], 1)
        self.assertEqual(sse["rust"]["streamed_first_text_latency_ms"]["n"], 0)

    def test_phase_rates_use_phase_active_duration(self):
        self.meta["phases"][0]["end_s"] = 2.5
        self.meta["phases"][1]["start_s"] = 2.5
        write_trace(self.records, self.meta, self.trace_path)
        for side, paths in (("python", self.python_paths), ("rust", self.rust_paths)):
            for pair, path in enumerate(paths, 1):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self._write_run(path, rows, side, pair)
        report = self._report()
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        groups = report["pairs"][0]["groups"]
        phase = next(
            row
            for row in groups
            if row["phase_id"] == "active" and row["traffic"] == "combined"
        )
        overall = next(row for row in groups if row["phase_id"] == "all")
        self.assertEqual(
            phase["python"]["active_slo_goodput"]["requests_per_second"], 2 / 2.5
        )
        self.assertEqual(phase["python"]["active_output_tokens_per_second"], 4 / 2.5)
        self.assertEqual(
            overall["python"]["active_slo_goodput"]["requests_per_second"], 2 / 3
        )
        self.assertEqual(overall["python"]["active_output_tokens_per_second"], 4 / 3)

    def test_malformed_trace_models_remain_ineligible_diagnostics(self):
        meta_path = self.trace_path.with_suffix(".meta.json")
        for models in (
            None,
            {},
            {SMALL: {}},
            {SMALL: None},
            {SMALL: {"revision": None}},
        ):
            with self.subTest(models=models):
                meta_path.write_text(json.dumps({**self.meta, "models": models}))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertIn(
                    "trace:request_metadata_mismatch", report["eligibility_reasons"]
                )
                self.assertEqual(len(report["pairs"][0]["python"]["raw_rows"]), 3)
                self.assertEqual(len(report["pairs"][0]["groups"]), 7)

    def test_malformed_identifiers_and_run_metadata_remain_diagnostic(self):
        meta_path = self.trace_path.with_suffix(".meta.json")
        run = self.rust_paths[0]
        original_meta = json.loads(run.with_suffix(".run.json").read_text())
        original_rows = [json.loads(line) for line in run.read_text().splitlines()]
        for field, value, reason in (
            ("declared_model_revisions", None, "declared_model_revisions_invalid"),
            ("implementation", ["rust"], "implementation_label_mismatch"),
            ("incomplete_reason", ["interrupted"], "invalid_incomplete_reason"),
            (
                "endpoint_snapshots",
                {
                    **original_meta["endpoint_snapshots"],
                    "warmups": [None, {"model": [SMALL], "status": "success"}],
                },
                "warmup_metadata_invalid",
            ),
        ):
            with self.subTest(field=field):
                metadata = dict(original_meta)
                metadata[field] = value
                if field == "incomplete_reason":
                    metadata.update(complete=False, status="incomplete")
                run.with_suffix(".run.json").write_text(json.dumps(metadata))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(reason in item for item in report["eligibility_reasons"])
                )
                self.assertEqual(len(report["pairs"][0]["python"]["raw_rows"]), 3)
        run.with_suffix(".run.json").write_text(json.dumps(original_meta))
        for field, value in (
            ("request_id", ["active-json"]),
            ("model", [SMALL]),
            ("phase_id", ["active"]),
        ):
            with self.subTest(result_field=field):
                rows = [dict(row) for row in original_rows]
                rows[0][field] = value
                self._write_run(run, rows, "rust", 1)
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertEqual(
                    report["pairs"][0]["rust"]["raw_rows"][0][field], value
                )
        run.write_text("".join(json.dumps(row) + "\n" for row in original_rows))
        for field in ("request_id", "model", "phase_id"):
            with self.subTest(trace_field=field):
                records = [dict(row) for row in self.records]
                records[0][field] = [records[0][field]]
                write_trace(records, self.meta, self.trace_path)
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertIn(
                    "trace:invalid_request_identity", report["eligibility_reasons"]
                )
                self.assertEqual(len(report["pairs"][0]["python"]["raw_rows"]), 3)
        meta_path.write_text(
            json.dumps(
                {**self.meta, "phases": [{"id": ["active"]}, self.meta["phases"][1]]}
            )
        )
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        self.assertIn("trace:request_metadata_mismatch", report["eligibility_reasons"])

    def test_malformed_trace_and_digest_shapes_keep_diagnostic_report(self):
        run = self.rust_paths[0]
        original_run = json.loads(run.with_suffix(".run.json").read_text())
        for field in ("rust_release_binary_sha256", "server_runtime_manifest_sha256"):
            with self.subTest(field=field):
                run.with_suffix(".run.json").write_text(
                    json.dumps({**original_run, field: ["b" * 64]})
                )
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(
                        "mismatch" in reason or "invalid" in reason
                        for reason in report["eligibility_reasons"]
                    )
                )
                self.assertEqual(len(report["pairs"][0]["rust"]["raw_rows"]), 3)
        run.with_suffix(".run.json").write_text(json.dumps(original_run))
        meta_path = self.trace_path.with_suffix(".meta.json")
        meta_path.write_text("[]")
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        self.assertIn("trace:metadata_not_object", report["eligibility_reasons"])
        self.assertEqual(len(report["pairs"][0]["python"]["raw_rows"]), 3)
        write_trace(self.records, self.meta, self.trace_path)
        rows = [json.loads(line) for line in self.trace_path.read_text().splitlines()]
        rows[0] = None
        self.trace_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        self.assertIn("trace:invalid_request_identity", report["eligibility_reasons"])
        self.assertEqual(report["trace"]["request_count"], 3)
        self.assertEqual(len(report["pairs"][0]["python"]["raw_rows"]), 3)

    def test_contradictory_run_evidence_is_ineligible(self):
        run = self.rust_paths[0]
        original = json.loads(run.with_suffix(".run.json").read_text())
        cases = (
            ("incomplete_reason", "interrupted", "complete_run_has_incomplete_reason"),
            ("post_ownership_clear", False, "post_ownership_status_inconsistent"),
            ("replay_elapsed_s", 2.0, "observation_window_metadata_inconsistent"),
        )
        for field, value, reason in cases:
            with self.subTest(field=field):
                run.with_suffix(".run.json").write_text(
                    json.dumps({**original, field: value})
                )
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(reason in entry for entry in report["eligibility_reasons"])
                )
                self.assertEqual(len(report["pairs"][0]["rust"]["raw_rows"]), 3)
        run.with_suffix(".run.json").write_text(json.dumps(original))
        self.assertTrue(self._report()["comparison_eligible"])

    def test_trace_row_revision_must_match_trace_metadata(self):
        self.records[0]["model_revision"] = "other"
        write_trace(self.records, self.meta, self.trace_path)
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        self.assertIn("trace:request_metadata_mismatch", report["eligibility_reasons"])

    def test_goodput_includes_exactly_ten_seconds_but_excludes_active_boundary(self):
        records = {}
        members = []
        for request_id, completion in (
            ("slo", 11.0),
            ("late_slo", 11.001),
            ("boundary", 15.0),
            ("drain", 16.0),
        ):
            records[request_id] = {"scheduled_offset_s": 1.0, "stream": False}
            members.append(
                {
                    "request_id": request_id,
                    "row": {
                        "status": "success",
                        "completion_offset_s": completion,
                        "actual_submit_offset_s": 1.01,
                        "scheduled_arrival_offset_s": 1.0,
                        "completion_ms": (completion - 1.01) * 1000,
                        "completion_tokens": 2,
                        "scheduling_delay_ms": 10,
                    },
                }
            )
        summary = _summary(members, records, active_end=15.0, duration_end=20.0)
        self.assertEqual(
            summary["active_slo_goodput"]["completed_within_slo_before_boundary"], 1
        )
        self.assertEqual(summary["drain_period_successes"], 2)
        self.assertEqual(summary["completed_after_observation_window"], 0)

    def test_scaled_replay_uses_ten_logical_seconds_for_goodput(self):
        records = {
            key: {"scheduled_offset_s": 1.0, "stream": False}
            for key in ("at_slo", "past_slo")
        }
        members = [
            {
                "request_id": key,
                "row": {
                    "status": "success",
                    "completion_offset_s": completed,
                    "actual_submit_offset_s": 0.01,
                    "completion_ms": (completed - 0.01) * 1000,
                    "completion_tokens": 1,
                },
            }
            for key, completed in (("at_slo", 0.11), ("past_slo", 0.111))
        ]
        summary = _summary(
            members, records, active_end=0.3, duration_end=0.4, time_scale=100
        )
        self.assertEqual(
            summary["active_slo_goodput"]["completed_within_slo_before_boundary"], 1
        )
        self.assertEqual(summary["drain_period_successes"], 0)

    def test_missing_or_invalid_observation_boundaries_keep_after_window_unavailable(
        self,
    ):
        trace_meta_path = self.trace_path.with_suffix(".meta.json")
        original = json.loads(trace_meta_path.read_text())
        for field, value in (
            ("duration_s", None),
            ("duration_s", "invalid"),
            ("active_observation_end_s", None),
            ("active_observation_end_s", "invalid"),
        ):
            with self.subTest(field=field, value=value):
                metadata = dict(original)
                metadata[field] = value
                trace_meta_path.write_text(json.dumps(metadata))
                report = self._report()
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(
                    any(
                        "observation_boundaries_missing_or_invalid" in reason
                        for reason in report["eligibility_reasons"]
                    )
                )
                for pair in report["pairs"]:
                    for group in pair["groups"]:
                        self.assertIsNone(
                            group["python"]["completed_after_observation_window"]
                        )
                        self.assertIsNone(
                            group["rust"]["completed_after_observation_window"]
                        )
        trace_meta_path.write_text(json.dumps(original))

    def test_pair_config_mismatch_is_ineligible_and_exact_file_count_required(self):
        self._write_run(
            self.rust_paths[0],
            list(self.results.values()),
            "rust",
            1,
            config_hash="e" * 64,
        )
        report = self._report()
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(
            any(
                "serving_config_sha256_mismatch" in reason
                for reason in report["eligibility_reasons"]
            )
        )
        with self.assertRaises(ValueError):
            compare_gateway_pairs(
                self.trace_path, self.python_paths[:2], self.rust_paths
            )


if __name__ == "__main__":
    unittest.main()
