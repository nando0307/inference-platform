import asyncio
import json
import socket
import tempfile
import threading
import types
import unittest
from pathlib import Path

from benchmarks.client import _summary
from benchmarks import multi_gpu_serving as protocol
from benchmarks.multi_gpu_serving import (LONG, REPEATS, SHORT, WARMUPS, _lifecycle,
                                          _partition_by_model, _save_protocol)
from src.serving_config import load_config
from src.vllm_engine import HIGH_MODEL, LOW_MODEL
from unittest.mock import patch


def row(phase, *, status="success", http_status=200, tokens=10, e2e_ms=100.0, first_text_ms=20.0):
    return {"phase": phase, "status": status, "http_status": http_status,
            "completion_tokens": tokens, "e2e_ms": e2e_ms, "first_text_ms": first_text_ms}


def failure_row(model, *, status="success", http_status=200):
    return {"case": "short-input-short-output", "model": model,
            "status": status, "http_status": http_status}


class SummaryTests(unittest.TestCase):
    def test_summary_aggregates_only_measured_rows(self):
        rows = ([row("warmup", tokens=1000, e2e_ms=9000.0) for _ in range(WARMUPS)]
                + [row("measured") for _ in range(REPEATS)])
        summary = _summary(rows, 2.0)
        self.assertEqual(summary["measured_requests"], REPEATS)
        self.assertEqual(summary["successes"], REPEATS)
        self.assertEqual(summary["successful_completion_tokens"], REPEATS * 10)
        self.assertEqual(summary["output_tokens_per_second"], REPEATS * 10 / 2.0)
        self.assertEqual(summary["e2e_ms"]["max"], 100.0)
        self.assertEqual(summary["first_text_ms"]["max"], 20.0)

    def test_summary_counts_measured_rejections_errors_and_cancellations(self):
        rows = [row("warmup")]
        rows += [row("measured", status="rejected", http_status=429)]
        rows += [row("measured", status="error", http_status=503)]
        rows += [row("measured", status="canceled")]
        rows += [row("measured") for _ in range(REPEATS - 3)]
        summary = _summary(rows, 1.0)
        self.assertEqual(summary["measured_requests"], REPEATS)
        self.assertEqual(summary["successes"], REPEATS - 3)
        self.assertEqual(summary["rejections"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["canceled"], 1)
        self.assertEqual(summary["successful_completion_tokens"], (REPEATS - 3) * 10)


class LifecycleEvidenceTests(unittest.TestCase):
    metrics = {"uptime_seconds": 42.5,
               "workers": {"small-0": {"ready_seconds_after_start": 12.5},
                           "large-1": {"ready_seconds_after_start": 20.0}}}
    workers = ["small-0", "large-1"]

    def shutdown(self, exit_status=0, small=True, large=True):
        return {"gateway_exit_status": exit_status,
                "workers_stopped": {"small-0": small, "large-1": large}}

    def test_orderly_shutdown_with_every_worker_stopped_completes_the_artifact(self):
        lifecycle = _lifecycle(self.metrics, self.workers, self.shutdown())
        self.assertTrue(lifecycle["complete"])
        self.assertEqual(lifecycle["startup"]["gateway_uptime_seconds"], 42.5)
        self.assertEqual(lifecycle["startup"]["worker_ready_seconds_after_start"],
                         {"small-0": 12.5, "large-1": 20.0})
        self.assertEqual(lifecycle["cleanup"]["gateway_exit_status"], 0)
        self.assertTrue(all(lifecycle["cleanup"]["workers_stopped"].values()))

    def test_unconfirmed_worker_teardown_or_crashed_gateway_blocks_completion(self):
        self.assertFalse(_lifecycle(self.metrics, self.workers,
                                    self.shutdown(large=False))["complete"])
        self.assertFalse(_lifecycle(self.metrics, self.workers,
                                    self.shutdown(exit_status=1))["complete"])
        self.assertFalse(_lifecycle(self.metrics, self.workers,
                                    self.shutdown(exit_status=None))["complete"])

    def test_empty_or_unknown_worker_set_never_completes(self):
        self.assertFalse(_lifecycle(self.metrics, [],
                                    {"gateway_exit_status": 0, "workers_stopped": {}})["complete"])
        self.assertFalse(_lifecycle(self.metrics, self.workers,
                                    {"gateway_exit_status": 0, "workers_stopped": {}})["complete"])
        self.assertFalse(_lifecycle({"workers": {}}, self.workers, self.shutdown())["complete"])
        self.assertFalse(_lifecycle(
            {"uptime_seconds": 1.0, "workers": {"small-0": {}}},
            self.workers, self.shutdown())["complete"])


class ProtocolArtifactTests(unittest.TestCase):
    def test_interrupted_case_and_remaining_cases_persist_incomplete(self):
        async def run_request(client, url, workload, case, phase, iteration):
            run_request.calls += 1
            if run_request.calls == REPEATS + WARMUPS + 1:
                raise RuntimeError("injected request failure")
            return {**row(phase), "model": workload["model"], "case": case["name"]}
        run_request.calls = 0

        workloads = {}
        config = load_config(Path(__file__).parents[1] / "configs/serving-a.json")
        for model in (LOW_MODEL, HIGH_MODEL):
            revision = next(item.revision for item in config.models.values() if item.id == model)
            workloads[model] = {
                "model": model, "model_revision": revision, "tokenizer_revision": revision,
                "chat_template_sha256": "fixture",
                "cases": [{"name": SHORT}, {"name": LONG}],
            }

        class Client:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def get(self, url):
                if url.endswith("/ready"):
                    return types.SimpleNamespace(status_code=200, json=lambda: {})
                return types.SimpleNamespace(json=lambda: {"workers": {"large-1": {"state": "ready"}}})

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "protocol.json"
            with patch.object(protocol, "_load_workload", side_effect=lambda path: workloads[
                    LOW_MODEL if "small" in path else HIGH_MODEL]), \
                 patch.object(protocol, "run_request", side_effect=run_request), \
                 patch.object(protocol, "environment", return_value={}), \
                 patch.object(protocol.httpx, "AsyncClient", return_value=Client()):
                with self.assertRaisesRegex(RuntimeError, "injected request failure"):
                    asyncio.run(protocol.run_protocol(
                        "http://127.0.0.1:8000", "A", config, "small.json", "large.json",
                        "large-1", output))

            artifact = json.loads(output.read_text())
            self.assertEqual(artifact["status"], "incomplete")
            self.assertEqual(len(artifact["cases"]), 8)
            self.assertEqual([case["status"] for case in artifact["cases"]],
                             ["pass", *["incomplete"] * 7])
            self.assertEqual(len(artifact["cases"][0]["rows"]), REPEATS + WARMUPS)

    def test_concurrent_writers_preserve_one_complete_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            barrier = threading.Barrier(2)
            errors = []
            artifacts = [{"writer": "first"}, {"writer": "second"}]

            def save(artifact):
                barrier.wait()
                try:
                    _save_protocol(path, artifact)
                except FileExistsError as error:
                    errors.append(error)

            threads = [threading.Thread(target=save, args=(artifact,)) for artifact in artifacts]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(len(errors), 1)
            self.assertIn(json.loads(path.read_text()), artifacts)

    def test_protocol_evidence_does_not_require_filesystem_hard_links(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(protocol.os, "link", side_effect=PermissionError(1, "not supported")):
            path = Path(directory) / "protocol.json"
            _save_protocol(path, {"status": "running"})
            with self.assertRaises(FileExistsError):
                _save_protocol(path, {"status": "replacement"})
            self.assertEqual(json.loads(path.read_text()), {"status": "running"})
            _save_protocol(path, {"status": "incomplete"}, update=True)
            self.assertEqual(json.loads(path.read_text()), {"status": "incomplete"})


class RunnerControlTests(unittest.TestCase):
    def test_private_runner_action_uses_bounded_json_line_exchange(self):
        parent, child = socket.socketpair()
        received = []
        def reply():
            received.append(parent.recv(1024))
            parent.sendall(b'{"ok":true,"exit_status":-15}\n')
        thread = threading.Thread(target=reply)
        thread.start()
        try:
            result = protocol._runner_action(child.fileno(), "stop_gateway")
            self.assertEqual(result, {"ok": True, "exit_status": -15})
            self.assertEqual(json.loads(received[0]), {"action": "stop_gateway"})
        finally:
            child.close()
            parent.close()
            thread.join(timeout=2)

    def test_legacy_arbitrary_pgid_options_are_rejected(self):
        with patch("sys.argv", ["multi_gpu_serving", "--url", "http://127.0.0.1:8000",
                                 "--config", "serving.json", "--small-workload", "small.json",
                                 "--large-workload", "large.json", "--failure-worker", "small-0",
                                 "--output", "protocol.json", "--fault-worker-pgid", "123"]), \
             patch.object(protocol, "load_config") as load_config:
            with self.assertRaises(SystemExit):
                protocol.main()
            load_config.assert_not_called()


class FailurePartitionTests(unittest.TestCase):
    def test_same_case_name_rows_partition_by_requested_model(self):
        rows = [failure_row("small", status="error", http_status=503),
                failure_row("large")]
        affected, unaffected = _partition_by_model(rows, "small")
        self.assertEqual(affected, [rows[0]])
        self.assertEqual(unaffected, [rows[1]])


if __name__ == "__main__":
    unittest.main()
