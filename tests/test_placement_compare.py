"""Tests for matched adaptive placement comparison and failure sensitivity."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.workload_generator.placement_compare import compare_runs


class PlacementComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records = [
            {"request_id": "r1", "phase_id": "pressure", "model": "small", "stream": False},
            {"request_id": "r2", "phase_id": "drain", "model": "large", "stream": True},
        ]
        self.trace = {"trace_id": "trace-1", "records": self.records,
                      "phases": [{"id": "pressure"}, {"id": "drain"}],
                      "models": {"small": {}, "large": {}}}
        self.identity = {
            "trace_sha256": "a", "trace_metadata_sha256": "b", "config_d_sha256": "c",
            "config_b_sha256": "d", "declared_model_revisions": {"small": "s", "large": "l"},
            "runtime_versions": {"python": "3.12"},
            "replay_settings": {"time_scale": 1, "duration_s": 900, "drain_timeout_s": 180},
            "source_commit": "commit", "source_bundle_sha256": "bundle",
            "observed_hardware_identity": {"kind": "cpu-fixture", "devices": [], "provenance": "fixture"},
        }

    def make_groups(self, *, latency=100, fail=False):
        groups = {policy: [] for policy in ("static-d", "static-b", "adaptive")}
        for policy in groups:
            for block in (1, 2, 3):
                path = self.root / f"{policy}-{block}.jsonl"
                rows = [
                    {"request_id": "r1", "server_request_id": f"{policy}-{block}-1",
                     "phase_id": "pressure", "model": "small", "stream": False,
                     "status": "error" if fail and policy == "adaptive" else "success",
                     "completion_ms": latency if policy == "adaptive" else 150,
                     "scheduled_latency_ms": latency if policy == "adaptive" else 150,
                     "completion_offset_s": 50, "completion_tokens": 10},
                    {"request_id": "r2", "server_request_id": f"{policy}-{block}-2",
                     "phase_id": "drain", "model": "large", "stream": True, "status": "success",
                     "completion_ms": 200, "scheduled_latency_ms": 200,
                     "completion_offset_s": 750, "first_text_ms": 25, "completion_tokens": 5},
                ]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                meta = {**self.identity, "policy": policy, "block": block, "trace_id": "trace-1",
                        "complete": True, "client_limited": False}
                path.with_suffix(".run.json").write_text(json.dumps(meta))
                groups[policy].append(path)
        return groups

    def test_nine_matched_arms_are_eligible_and_report_protocol_phase_model(self):
        report = compare_runs(self.make_groups(), self.trace)
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        self.assertEqual(len(report["blocks"]), 3)
        adaptive = report["blocks"][0]["arms"]["adaptive"]["metrics"]
        self.assertEqual(adaptive["pressure/small/json"]["slo_goodput"], 1)
        self.assertEqual(adaptive["drain/large/sse"]["drain_completions"], 1)
        self.assertEqual(adaptive["pressure/small/json"]["completion_latency_ms"]["n"], 1)

    def test_deliberately_slow_adaptive_arm_changes_reported_latency(self):
        fast = compare_runs(self.make_groups(latency=100), self.trace)
        slow = compare_runs(self.make_groups(latency=4_000), self.trace)
        key = "pressure/small/json"
        self.assertEqual(fast["arms"]["adaptive"][0]["metrics"][key]["completion_latency_ms"]["p50"], 100)
        self.assertEqual(slow["arms"]["adaptive"][0]["metrics"][key]["completion_latency_ms"]["p50"], 4_000)
        self.assertNotEqual(fast["blocks"][0]["descriptive_deltas"],
                            slow["blocks"][0]["descriptive_deltas"])

    def test_failure_is_preserved_and_comparison_stays_diagnostic(self):
        report = compare_runs(self.make_groups(fail=True), self.trace)
        self.assertTrue(report["comparison_eligible"])
        outcomes = report["arms"]["adaptive"][0]["metrics"]["pressure/small/json"]["outcomes"]
        self.assertEqual(outcomes["error"], 1)
        self.assertEqual(outcomes["success"], 0)

    def test_client_limited_or_identity_mismatch_makes_comparison_ineligible(self):
        groups = self.make_groups()
        meta_path = groups["static-b"][1].with_suffix(".run.json")
        metadata = json.loads(meta_path.read_text())
        metadata["client_limited"] = True
        metadata["trace_sha256"] = "different"
        meta_path.write_text(json.dumps(metadata))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("client limited" in reason for reason in report["eligibility_reasons"]))
        self.assertTrue(any("trace_sha256" in reason for reason in report["eligibility_reasons"]))

    def test_missing_samples_remain_unavailable(self):
        groups = self.make_groups()
        path = groups["adaptive"][0]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["completion_ms"] = None
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = compare_runs(groups, self.trace)
        sample = report["arms"]["adaptive"][0]["metrics"]["pressure/small/json"]["completion_latency_ms"]
        self.assertEqual(sample, {"n": 0, "p50": None, "p95": None, "p99": None})

    def test_transition_residency_and_gpu_coverage_are_reported(self):
        groups = self.make_groups()
        path = groups["adaptive"][0]
        meta_path = path.with_suffix(".run.json")
        metadata = json.loads(meta_path.read_text())
        metadata["operations"] = [{"operation_id": "op-1", "source": "D", "target": "B",
                                    "started_at_s": 40, "finished_at_s": 43,
                                    "committed_at_s": 42, "status": "succeeded"}]
        metadata["resource_samples"] = [
            {"at": 0, "coverage_available": True,
             "gpu": [{"physical_gpu_uuid": "GPU-a", "utilization_percent": 25,
                      "memory_used_bytes": 100, "telemetry": "available"}]},
            {"at": 1, "coverage_available": False,
             "gpu": [{"physical_gpu_uuid": "GPU-a", "utilization_percent": None,
                      "memory_used_bytes": None, "telemetry": "unavailable"}]},
        ]
        meta_path.write_text(json.dumps(metadata))
        (path.parent / "events.json").write_text(json.dumps([
            {"event": "process_owned", "worker": "small-1", "generation": 2,
             "timestamp": 10.0, "ownership_proven": True},
            {"event": "generation_retired", "worker": "small-1", "generation": 2,
             "timestamp": 70.0, "termination_proven": True},
        ]))
        report = compare_runs(groups, self.trace)
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        adaptive = report["blocks"][0]
        self.assertEqual(adaptive["transition_disruption"][0]["operation_id"], "op-1")
        telemetry = adaptive["arms"]["adaptive"]["resource_telemetry"]
        self.assertEqual(telemetry["sample_count"], 2)
        self.assertEqual(telemetry["available_sample_count"], 1)
        self.assertEqual(telemetry["expected_sample_count"], 900)
        residency = adaptive["routable_replica_seconds"]["adaptive"]
        self.assertEqual(residency["small_1_routable_seconds"], 678)
        self.assertEqual(residency["worker_process_residency"][0]["duration_seconds"], 60)


if __name__ == "__main__":
    unittest.main()
