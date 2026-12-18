"""Tests for matched adaptive placement comparison and failure sensitivity."""

import hashlib
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.workload_generator.placement_compare import compare_runs, main


class PlacementComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records = [
            {"request_id": "r1", "phase_id": "pressure", "model": "small", "stream": False,
             "scenario_id": "fixture", "trace_id": "trace-1", "model_revision": "s", "scheduled_offset_s": 0, "max_tokens": 16},
            {"request_id": "r2", "phase_id": "drain", "model": "large", "stream": True,
             "scenario_id": "fixture", "trace_id": "trace-1", "model_revision": "l", "scheduled_offset_s": 20, "max_tokens": 8},
        ]
        self.trace = {"trace_id": "trace-1", "records": self.records,
                      "trace_sha256": "a", "trace_metadata_sha256": "b",
                      "phases": [{"id": "pressure"}, {"id": "drain"}],
                      "models": {"small": {}, "large": {}}}
        self.identity = {
            "trace_sha256": "a", "trace_metadata_sha256": "b", "config_d_sha256": "c",
            "config_b_sha256": "d", "declared_model_revisions": {"small": "s", "large": "l"},
            "runtime_versions": {"python": "3.12"},
            "replay_settings": {"time_scale": 1, "duration_s": 900, "drain_timeout_s": 0},
            "source_commit": "commit", "source_bundle_sha256": "bundle",
            "observed_hardware_identity": {"kind": "cpu-fixture",
                                           "devices": [["GPU-a", "T4"], ["GPU-b", "T4"]],
                                           "provenance": "fixture"},
        }
        self.covered_samples = [{"at": second, "coverage_available": True,
                                 "gpu": self.gpu_pair(25, 100)} for second in range(684)]

    def gpu_pair(self, utilization, memory, telemetry="available"):
        return [{"physical_gpu_uuid": gpu, "utilization_percent": utilization,
                 "memory_used_bytes": memory, "telemetry": telemetry}
                for gpu in ("GPU-a", "GPU-b")]

    def make_groups(self, *, latency=100, fail=False):
        groups = {policy: [] for policy in ("static-d", "static-b", "adaptive")}
        for policy in groups:
            for block in (1, 2, 3):
                path = self.root / f"{policy}-{block}.jsonl"
                rows = [
                    {"request_id": "r1", "server_request_id": f"{policy}-{block}-1",
                     "phase_id": "pressure", "model": "small", "stream": False,
                     "scenario_id": "fixture", "trace_id": "trace-1", "model_revision": "s",
                     "scheduled_offset_s": 0, "actual_submit_offset_s": 0,
                     "status": "error" if fail and policy == "adaptive" else "success",
                     "completion_ms": None if fail and policy == "adaptive" else
                                      latency if policy == "adaptive" else 150,
                     "scheduled_latency_ms": None if fail and policy == "adaptive" else
                                             latency if policy == "adaptive" else 150,
                     "completion_offset_s": None if fail and policy == "adaptive" else
                                            (latency if policy == "adaptive" else 150) / 1000,
                     "completion_tokens": None if fail and policy == "adaptive" else 10},
                    {"request_id": "r2", "server_request_id": f"{policy}-{block}-2",
                     "phase_id": "drain", "model": "large", "stream": True, "status": "success",
                     "scenario_id": "fixture", "trace_id": "trace-1", "model_revision": "l",
                     "scheduled_offset_s": 20, "actual_submit_offset_s": 20,
                     "completion_ms": 730_000, "scheduled_latency_ms": 730_000,
                     "completion_offset_s": 750, "first_text_ms": 25,
                     "first_text_offset_s": 20.025, "completion_tokens": 5},
                ]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                meta = {**self.identity, "policy": policy, "block": block, "trace_id": "trace-1",
                        "complete": True, "client_limited": False, "event_log_complete": True,
                        "resource_samples": self.covered_samples,
                        "measurement_origin_monotonic": 100.0, "initial_snapshot_at_monotonic": 99.0,
                        "initial_snapshot": {"placement": "B" if policy == "static-b" else "D",
                                             "workers": {"small-0": {"state": "ready"},
                                                         "small-1": {"state": "ready" if policy == "static-b" else "stopped"},
                                                         "large-0": {"state": "ready"}}}}
                path.with_suffix(".run.json").write_text(json.dumps(meta))
                groups[policy].append(path)
        (self.root / "events.json").write_text("[]")
        return groups

    def test_cli_keeps_comparison_private_when_overwriting(self):
        groups = self.make_groups()
        trace = self.root / "trace.jsonl"
        trace.write_text("".join(json.dumps(row) + "\n" for row in self.records))
        trace.with_suffix(".meta.json").write_text(json.dumps(self.trace))
        for paths in groups.values():
            for path in paths:
                metadata_path = path.with_suffix(".run.json")
                metadata = json.loads(metadata_path.read_text())
                metadata["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
                metadata["trace_metadata_sha256"] = hashlib.sha256(trace.with_suffix(".meta.json").read_bytes()).hexdigest()
                metadata_path.write_text(json.dumps(metadata))
        output = self.root / "comparison.json"
        output.write_text("old, public artifact")
        output.chmod(0o644)
        args = ["--trace", str(trace)]
        for policy in ("static-d", "static-b", "adaptive"):
            args.extend([f"--{policy}", *(str(path) for path in groups[policy])])
        args.extend(["--output", str(output)])
        self.assertEqual(main(args), 0)
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        self.assertEqual(json.loads(output.read_text())["trace_id"], "trace-1")
        original = self.root / "other.json"
        original.write_text("untouched")
        output.unlink()
        output.symlink_to(original)
        self.assertEqual(main(args), 0)
        self.assertEqual(original.read_text(), "untouched")
        self.assertFalse(output.is_symlink())
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        original_trace = trace.read_bytes()
        trace.write_bytes(original_trace + b"\n")
        self.assertEqual(main(args), 2)
        self.assertTrue(any("trace_sha256" in reason for reason in
                            json.loads(output.read_text())["eligibility_reasons"]))
        trace.write_bytes(original_trace)
        metadata_path = trace.with_suffix(".meta.json")
        metadata_path.write_bytes(metadata_path.read_bytes() + b"\n")
        self.assertEqual(main(args), 2)
        self.assertTrue(any("trace_metadata_sha256" in reason for reason in
                            json.loads(output.read_text())["eligibility_reasons"]))

    def test_cli_reports_identity_mismatch_and_incomplete_active_telemetry(self):
        groups = self.make_groups()
        trace = self.root / "trace.jsonl"
        trace.write_text("".join(json.dumps(row) + "\n" for row in self.records))
        trace_meta = self.root / "trace.meta.json"
        trace_meta.write_text(json.dumps(self.trace))
        for paths in groups.values():
            for path in paths:
                metadata_path = path.with_suffix(".run.json")
                metadata = json.loads(metadata_path.read_text())
                metadata["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
                metadata["trace_metadata_sha256"] = hashlib.sha256(trace_meta.read_bytes()).hexdigest()
                metadata_path.write_text(json.dumps(metadata))

        output = self.root / "diagnostic.json"
        command = [sys.executable, "-m", "benchmarks.workload_generator.placement_compare",
                   "--trace", str(trace)]
        for policy in ("static-d", "static-b", "adaptive"):
            command.extend([f"--{policy}", *(str(path) for path in groups[policy])])
        command.extend(["--output", str(output)])

        mismatched_path = groups["static-b"][1].with_suffix(".run.json")
        mismatched = json.loads(mismatched_path.read_text())
        mismatched["trace_sha256"] = "wrong-trace-identity"
        mismatched_path.write_text(json.dumps(mismatched))
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = json.loads(output.read_text())
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("mismatched trace_sha256" in reason
                            for reason in report["eligibility_reasons"]))
        self.assertEqual(len(report["arms"]["static-b"]), 3)

        mismatched["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        mismatched_path.write_text(json.dumps(mismatched))
        incomplete_path = groups["adaptive"][2].with_suffix(".run.json")
        incomplete = json.loads(incomplete_path.read_text())
        incomplete["resource_samples"] = self.covered_samples[:683]
        incomplete_path.write_text(json.dumps(incomplete))
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = json.loads(output.read_text())
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("adaptive block 3: active GPU telemetry below 95% coverage" in reason
                            for reason in report["eligibility_reasons"]))
        telemetry = report["arms"]["adaptive"][2]["resource_telemetry"]
        self.assertEqual(telemetry["available_sample_count"], 683)

    def test_nine_matched_arms_are_eligible_and_report_protocol_phase_model(self):
        report = compare_runs(self.make_groups(), self.trace)
        self.assertTrue(report["comparison_eligible"], report["eligibility_reasons"])
        self.assertEqual(report["arms"]["adaptive"][0]["resource_telemetry"]["available_sample_count"], 684)
        self.assertEqual(len(report["blocks"]), 3)
        adaptive = report["blocks"][0]["arms"]["adaptive"]["metrics"]
        self.assertEqual(adaptive["pressure/small/json"]["slo_within_window_count"], 1)
        self.assertEqual(adaptive["pressure/small/json"]["slo_goodput_per_second"], 1 / 720)
        self.assertEqual(adaptive["drain/large/sse"]["drain_completions"], 1)
        self.assertEqual(adaptive["pressure/small/json"]["completion_latency_ms"]["n"], 1)

    def test_deliberately_slow_adaptive_arm_changes_reported_latency(self):
        fast = compare_runs(self.make_groups(latency=100), self.trace)
        slow = compare_runs(self.make_groups(latency=12_000), self.trace)
        key = "pressure/small/json"
        self.assertEqual(fast["arms"]["adaptive"][0]["metrics"][key]["completion_latency_ms"]["p50"], 100)
        self.assertEqual(slow["arms"]["adaptive"][0]["metrics"][key]["completion_latency_ms"]["p50"], 12_000)
        self.assertNotEqual(fast["blocks"][0]["descriptive_deltas"],
                            slow["blocks"][0]["descriptive_deltas"])
        self.assertEqual(slow["blocks"][0]["descriptive_deltas"][key]
                         ["adaptive_minus_static-d_slo_goodput_per_second"], -1 / 720)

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

    def test_post_window_completion_is_ineligible_even_if_marked_complete(self):
        groups = self.make_groups()
        path = groups["adaptive"][0]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1].update(completion_offset_s=901, completion_ms=881_000,
                       scheduled_latency_ms=881_000)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("trace window exceeded" in reason for reason in report["eligibility_reasons"]))

    def test_result_identity_and_measurements_must_match_trace_before_reporting(self):
        changes = {"model": "large", "phase_id": "drain", "stream": True,
                   "scheduled_offset_s": 1, "scenario_id": "other", "trace_id": "other",
                   "model_revision": "other", "completion_ms": float("nan"),
                   "completion_tokens": -1, "actual_submit_offset_s": -2,
                   "scheduled_latency_ms": "bad", "queue_wait_ms": float("inf")}
        for field, value in changes.items():
            with self.subTest(field=field):
                groups = self.make_groups()
                path = groups["adaptive"][0]
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                rows[0][field] = value
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                report = compare_runs(groups, self.trace)
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(any("invalid or mismatched result evidence" in reason
                                    for reason in report["eligibility_reasons"]))
                self.assertEqual(report["arms"]["adaptive"][0]["metrics"]
                                 ["pressure/small/json"]["scheduled"], 0)

    def test_inconsistent_result_timing_is_diagnostic(self):
        changes = [
            (0, "completion_ms", 120), (0, "scheduled_latency_ms", 120),
            (0, "actual_submit_offset_s", .01), (0, "scheduling_delay_ms", 10),
            (0, "scheduled_latency_ms", None), (1, "first_text_ms", 35),
            (1, "first_text_offset_s", 20.035),
        ]
        for index, field, value in changes:
            with self.subTest(field=field, index=index):
                groups = self.make_groups()
                path = groups["adaptive"][0]
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                rows[index][field] = value
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                report = compare_runs(groups, self.trace)
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(any("invalid or mismatched result evidence" in reason
                                    for reason in report["eligibility_reasons"]))
                self.assertEqual(report["arms"]["adaptive"][0]["metrics"]
                                 ["pressure/small/json"]["scheduled"], 0)

    def test_token_and_queue_metrics_cannot_exceed_request_limits(self):
        for index, field, value in ((0, "completion_tokens", 17),
                                    (1, "completion_tokens", 9),
                                    (0, "queue_wait_ms", 110),
                                    (1, "queue_wait_ms", 730_010)):
            with self.subTest(index=index, field=field):
                groups = self.make_groups()
                path = groups["adaptive"][0]
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                rows[index][field] = value
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                report = compare_runs(groups, self.trace)
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(any("invalid or mismatched result evidence" in reason
                                    for reason in report["eligibility_reasons"]))
                self.assertEqual(report["arms"]["adaptive"][0]["metrics"]
                                 ["pressure/small/json"]["scheduled"], 0)

    def test_active_coverage_requires_at_least_684_complete_seconds(self):
        for active in (None, 0, 683):
            with self.subTest(active=active):
                groups = self.make_groups()
                path = groups["adaptive"][0].with_suffix(".run.json")
                metadata = json.loads(path.read_text())
                if active is None:
                    metadata.pop("resource_samples")
                else:
                    metadata["resource_samples"] = self.covered_samples[:active] + [
                        {"at": second, "coverage_available": True, "gpu": self.gpu_pair(25, 100)}
                        for second in range(720, 900)]
                path.write_text(json.dumps(metadata))
                report = compare_runs(groups, self.trace)
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(any("adaptive block 1: active GPU telemetry below 95% coverage" in reason
                                    for reason in report["eligibility_reasons"]))
                telemetry = report["arms"]["adaptive"][0]["resource_telemetry"]
                self.assertEqual(telemetry["available_sample_count"], active or 0)
                self.assertEqual(telemetry["drain"]["available_sample_count"], 0 if active is None else 180)

    def test_drain_only_telemetry_cannot_establish_active_coverage(self):
        groups = self.make_groups()
        path = groups["adaptive"][0].with_suffix(".run.json")
        metadata = json.loads(path.read_text())
        metadata["resource_samples"] = [
            {"at": second, "coverage_available": True,
             "gpu": self.gpu_pair(80, 100)} for second in range(720, 900)]
        path.write_text(json.dumps(metadata))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("active GPU telemetry below 95% coverage" in reason
                            for reason in report["eligibility_reasons"]))
        telemetry = report["arms"]["adaptive"][0]["resource_telemetry"]
        self.assertEqual(telemetry["coverage_fraction"], 0)
        self.assertEqual(telemetry["gpus"], {})
        self.assertEqual(telemetry["drain"]["coverage_fraction"], 1)

    def test_available_gpu_sample_requires_two_identified_measured_devices(self):
        missing_cases = [[], self.gpu_pair(25, 100)[:1],
                         self.gpu_pair(25, None), self.gpu_pair(None, 100),
                         self.gpu_pair(25, 100, "unavailable"),
                         [{**device, "physical_gpu_uuid": "other"} for device in self.gpu_pair(25, 100)]]
        for devices in missing_cases:
            with self.subTest(devices=devices):
                groups = self.make_groups()
                path = groups["adaptive"][0].with_suffix(".run.json")
                metadata = json.loads(path.read_text())
                metadata["resource_samples"] = [{"at": 0, "coverage_available": True,
                                                 "gpu": devices}]
                path.write_text(json.dumps(metadata))
                report = compare_runs(groups, self.trace)
                self.assertFalse(report["comparison_eligible"])
                self.assertTrue(any("invalid resource telemetry" in reason
                                    for reason in report["eligibility_reasons"]))
                telemetry = report["arms"]["adaptive"][0]["resource_telemetry"]
                self.assertEqual(telemetry["coverage_fraction"], 0)
                self.assertEqual(telemetry["gpus"], {})

    def test_gpu_coverage_and_distributions_share_available_device_evidence(self):
        for at in (0, 721):
            for devices in (self.gpu_pair(25, 100),
                            [{**self.gpu_pair(25, 100)[0], "telemetry": "unavailable"},
                             self.gpu_pair(25, 100)[1]]):
                with self.subTest(at=at, devices=devices):
                    groups = self.make_groups()
                    path = groups["adaptive"][0].with_suffix(".run.json")
                    metadata = json.loads(path.read_text())
                    metadata["resource_samples"] = [{"at": at, "coverage_available": False,
                                                     "gpu": devices}]
                    path.write_text(json.dumps(metadata))
                    report = compare_runs(groups, self.trace)
                    self.assertFalse(report["comparison_eligible"])
                    self.assertTrue(any("invalid resource telemetry" in reason
                                        for reason in report["eligibility_reasons"]))
                    telemetry = report["arms"]["adaptive"][0]["resource_telemetry"]
                    self.assertEqual(telemetry["gpus"], {})
                    self.assertEqual(telemetry["drain"]["gpus"], {})

        groups = self.make_groups()
        path = groups["adaptive"][0].with_suffix(".run.json")
        metadata = json.loads(path.read_text())
        metadata["resource_samples"] = [{"at": 0, "coverage_available": False,
                                         "gpu": [self.gpu_pair(25, 100)[0],
                                                 self.gpu_pair(None, None, "unavailable")[1]]}]
        path.write_text(json.dumps(metadata))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("active GPU telemetry below 95% coverage" in reason
                            for reason in report["eligibility_reasons"]))
        telemetry = report["arms"]["adaptive"][0]["resource_telemetry"]
        self.assertEqual(telemetry["coverage_fraction"], 0)
        self.assertEqual(telemetry["gpus"]["GPU-a"]["utilization_percent"]["p50"], 25)
        self.assertNotIn("GPU-b", telemetry["gpus"])

    def test_invalid_gpu_sample_is_diagnostic_not_counted(self):
        groups = self.make_groups()
        path = groups["adaptive"][0].with_suffix(".run.json")
        metadata = json.loads(path.read_text())
        metadata["resource_samples"] = [{"at": 0, "coverage_available": True,
                                         "gpu": [{"physical_gpu_uuid": "GPU-a",
                                                  "utilization_percent": float("nan")}]}]
        path.write_text(json.dumps(metadata))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("invalid resource telemetry" in reason for reason in report["eligibility_reasons"]))
        self.assertEqual(report["arms"]["adaptive"][0]["resource_telemetry"]["gpus"], {})

    def test_missing_success_timing_is_ineligible_and_unavailable(self):
        groups = self.make_groups()
        path = groups["adaptive"][0]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["completion_ms"] = None
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        sample = report["arms"]["adaptive"][0]["metrics"]["pressure/small/json"]["completion_latency_ms"]
        self.assertEqual(sample, {"n": 0, "p50": None, "p95": None, "p99": None})

    def test_removal_drain_ends_routability_before_commit(self):
        groups = self.make_groups()
        path = groups["adaptive"][0]
        meta_path = path.with_suffix(".run.json")
        metadata = json.loads(meta_path.read_text())
        metadata["operations"] = [
            {"operation_id": "add-1", "source": "D", "target": "B",
             "status": "succeeded", "committed_at_s": 30},
            {"operation_id": "remove-1", "source": "B", "target": "D",
             "status": "succeeded", "committed_at_s": 160},
        ]
        meta_path.write_text(json.dumps(metadata))
        events = [
            {"event": "ready", "worker": "small-1", "timestamp": 120.0},
            {"event": "placement_committed", "timestamp": 130.0, "target": "B",
             "workers": ["large-0", "small-0", "small-1"], "operation_id": "add-1"},
            {"event": "placement_drain_started", "worker": "small-1", "timestamp": 200.0,
             "operation_id": "remove-1"},
            {"event": "placement_committed", "timestamp": 260.0, "target": "D",
             "workers": ["large-0", "small-0"], "operation_id": "remove-1"},
        ]
        (self.root / "events.json").write_text(json.dumps(events))
        report = compare_runs(groups, self.trace)
        self.assertEqual(report["blocks"][0]["routable_replica_seconds"]["adaptive"]
                         ["small_1_routable_seconds"], 70)
        (self.root / "events.json").write_text(json.dumps(events[:2] + events[3:]))
        report = compare_runs(groups, self.trace)
        self.assertIsNone(report["blocks"][0]["routable_replica_seconds"]["adaptive"]
                          ["small_1_routable_seconds"])
        self.assertFalse(report["comparison_eligible"])

    def test_failed_removal_requires_restoration_evidence(self):
        groups = self.make_groups()
        path = groups["adaptive"][0].with_suffix(".run.json")
        metadata = json.loads(path.read_text())
        metadata["operations"] = [
            {"operation_id": "add-1", "source": "D", "target": "B",
             "status": "succeeded", "committed_at_s": 30},
            {"operation_id": "remove-1", "source": "B", "target": "D",
             "status": "rolled_back", "finished_at_s": 165},
        ]
        path.write_text(json.dumps(metadata))
        events = [
            {"event": "ready", "worker": "small-1", "timestamp": 120.0, "generation": 1},
            {"event": "placement_committed", "timestamp": 130.0, "target": "B",
             "workers": ["large-0", "small-0", "small-1"], "operation_id": "add-1"},
            {"event": "placement_drain_started", "worker": "small-1", "timestamp": 200.0,
             "operation_id": "remove-1", "generation": 1},
        ]
        event_path = self.root / "events.json"
        event_path.write_text(json.dumps(events))
        missing = compare_runs(groups, self.trace)
        self.assertIsNone(missing["blocks"][0]["routable_replica_seconds"]["adaptive"]
                          ["small_1_routable_seconds"])
        self.assertFalse(missing["comparison_eligible"])
        events.append({"event": "ready", "worker": "small-1", "timestamp": 250.0,
                       "generation": 1, "placement_operation": "restore_replica"})
        event_path.write_text(json.dumps(events))
        restored = compare_runs(groups, self.trace)
        self.assertEqual(restored["blocks"][0]["routable_replica_seconds"]["adaptive"]
                         ["small_1_routable_seconds"], 640)

    def test_transition_disruption_counts_overlap_and_exposes_missing_end_times(self):
        groups = self.make_groups()
        adaptive_meta = groups["adaptive"][0].with_suffix(".run.json")
        metadata = json.loads(adaptive_meta.read_text())
        metadata["operations"] = [{"operation_id": "op-1", "source": "D", "target": "B",
                                    "status": "succeeded", "started_at_s": 30,
                                    "finished_at_s": 40, "committed_at_s": 35}]
        adaptive_meta.write_text(json.dumps(metadata))
        for policy in groups:
            path = groups[policy][0]
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0].update(actual_submit_offset_s=29, completion_offset_s=45,
                           completion_ms=16_000, scheduled_latency_ms=45_000)
            rows[1].update(actual_submit_offset_s=28, completion_offset_s=None,
                           status="timeout", completion_ms=None, scheduled_latency_ms=None,
                           first_text_ms=None, first_text_offset_s=None)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = compare_runs(groups, self.trace)
        window = report["blocks"][0]["transition_disruption"][0]
        for policy in ("adaptive", "static_d", "static_b"):
            self.assertEqual(window[policy]["requests"], 1)
            self.assertEqual(window[policy]["outcomes"]["success"], 1)
            self.assertEqual(window[policy]["possible_overlap_missing_completion_time"], 1)
            self.assertEqual(window[policy]["missing_completion_time"], 0)

        for policy in groups:
            path = groups[policy][0]
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[1]["completion_offset_s"] = 28.5
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        window = compare_runs(groups, self.trace)["blocks"][0]["transition_disruption"][0]
        for policy in ("adaptive", "static_d", "static_b"):
            self.assertEqual(window[policy]["requests"], 1)
            self.assertEqual(window[policy]["possible_overlap_missing_completion_time"], 0)

        for policy in groups:
            path = groups[policy][0]
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[1]["actual_submit_offset_s"] = 35
            rows[1]["completion_offset_s"] = None
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = compare_runs(groups, self.trace)
        window = report["blocks"][0]["transition_disruption"][0]
        for policy in ("adaptive", "static_d", "static_b"):
            self.assertEqual(window[policy]["requests"], 2)
            self.assertEqual(window[policy]["outcomes"]["timeout"], 1)
            self.assertEqual(window[policy]["possible_overlap_missing_completion_time"], 0)
            self.assertEqual(window[policy]["missing_completion_time"], 1)

    def test_gpu_coverage_excludes_extra_drain_samples(self):
        groups = self.make_groups()
        path = groups["adaptive"][0].with_suffix(".run.json")
        metadata = json.loads(path.read_text())
        metadata["resource_samples"] = [
            {"at": second, "coverage_available": True,
             "gpu": self.gpu_pair(25 if second < 720 else 75, second)} for second in range(1080)
        ]
        path.write_text(json.dumps(metadata))
        report = compare_runs(groups, self.trace)
        telemetry = report["arms"]["adaptive"][0]["resource_telemetry"]
        self.assertEqual(telemetry["sample_count"], 720)
        self.assertEqual(telemetry["coverage_fraction"], 1)
        self.assertEqual(telemetry["gpus"]["GPU-a"]["utilization_percent"]["n"], 720)
        self.assertEqual(telemetry["gpus"]["GPU-a"]["utilization_percent"]["p50"], 25)
        self.assertEqual(telemetry["drain"]["sample_count"], 180)
        self.assertEqual(telemetry["drain"]["gpus"]["GPU-a"]["utilization_percent"]["p50"], 75)

    def test_static_unready_interval_reduces_routable_replica_time(self):
        groups = self.make_groups()
        (self.root / "events.json").write_text(json.dumps([
            {"event": "unready", "worker": "small-1", "timestamp": 200.0},
            {"event": "ready", "worker": "small-1", "timestamp": 300.0},
        ]))
        report = compare_runs(groups, self.trace)
        self.assertEqual(report["blocks"][0]["routable_replica_seconds"]["static-b"]
                         ["small_1_routable_seconds"], 620)
        self.assertEqual(report["blocks"][0]["routable_replica_seconds"]["static-d"]
                         ["small_1_routable_seconds"], 0)

    def test_missing_event_coverage_is_unproven(self):
        groups = self.make_groups()
        path = groups["static-b"][0].with_suffix(".run.json")
        metadata = json.loads(path.read_text())
        metadata["event_log_complete"] = False
        path.write_text(json.dumps(metadata))
        report = compare_runs(groups, self.trace)
        self.assertIsNone(report["blocks"][0]["routable_replica_seconds"]["static-b"]
                          ["small_1_routable_seconds"])
        self.assertFalse(report["comparison_eligible"])

    def test_transition_residency_and_gpu_coverage_are_reported(self):
        groups = self.make_groups()
        path = groups["adaptive"][0]
        meta_path = path.with_suffix(".run.json")
        metadata = json.loads(meta_path.read_text())
        metadata["operations"] = [{"operation_id": "op-1", "source": "D", "target": "B",
                                    "started_at_s": 40, "finished_at_s": 43,
                                    "committed_at_s": 42, "status": "succeeded"}]
        metadata["resource_samples"] = [
            {"at": 0, "coverage_available": True, "gpu": self.gpu_pair(25, 100)},
            {"at": 1, "coverage_available": False,
             "gpu": self.gpu_pair(None, None, "unavailable")},
            {"at": 901, "coverage_available": True, "gpu": self.gpu_pair(99, 200)},
        ]
        meta_path.write_text(json.dumps(metadata))
        (path.parent / "events.json").write_text(json.dumps([
            {"event": "ready", "worker": "small-1", "timestamp": 140.0},
            {"event": "placement_committed", "timestamp": 142.0, "target": "B",
             "workers": ["large-0", "small-0", "small-1"], "operation_id": "op-1"},
            {"event": "process_owned", "worker": "small-1", "generation": 2,
             "timestamp": 10.0, "ownership_proven": True},
            {"event": "generation_retired", "worker": "small-1", "generation": 2,
             "timestamp": 70.0, "termination_proven": True},
        ]))
        report = compare_runs(groups, self.trace)
        self.assertFalse(report["comparison_eligible"])
        self.assertTrue(any("active GPU telemetry below 95% coverage" in reason
                            for reason in report["eligibility_reasons"]))
        adaptive = report["blocks"][0]
        self.assertEqual(adaptive["transition_disruption"][0]["operation_id"], "op-1")
        telemetry = adaptive["arms"]["adaptive"]["resource_telemetry"]
        self.assertEqual(telemetry["sample_count"], 2)
        self.assertEqual(telemetry["gpus"]["GPU-a"]["utilization_percent"]["n"], 1)
        self.assertEqual(telemetry["available_sample_count"], 1)
        self.assertEqual(telemetry["expected_sample_count"], 720)
        residency = adaptive["routable_replica_seconds"]["adaptive"]
        self.assertEqual(residency["small_1_routable_seconds"], 678)
        self.assertEqual(residency["worker_process_residency"][0]["duration_seconds"], 60)


if __name__ == "__main__":
    unittest.main()
