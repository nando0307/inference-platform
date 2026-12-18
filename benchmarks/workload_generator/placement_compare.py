"""Compare three matched blocks of static-D, static-B, and adaptive D/B runs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .recorder import percentile

POLICIES = ("static-d", "static-b", "adaptive")
IDENTITY_FIELDS = (
    "trace_sha256", "trace_metadata_sha256", "config_d_sha256", "config_b_sha256",
    "declared_model_revisions", "runtime_versions", "replay_settings", "source_commit",
    "source_bundle_sha256", "observed_hardware_identity",
)
SUCCESS = "success"


def _load(path):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    run_path = path.with_suffix(".run.json")
    metadata = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    event_path = path.parent / "events.json"
    if event_path.exists():
        metadata["events"] = json.loads(event_path.read_text(encoding="utf-8"))
    return rows, metadata


def _distribution(values):
    values = [value for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
    return {"n": len(values), "p50": percentile(values, .50),
            "p95": percentile(values, .95), "p99": percentile(values, .99)}


def _metric(rows, field, predicate=lambda row: True):
    return _distribution([row[field] for row in rows if predicate(row) and row.get(field) is not None])


def _resource_summary(metadata, start=0, end=720):
    expected_seconds = end - start
    samples = [sample for sample in metadata.get("resource_samples", [])
               if type(sample.get("at_s", sample.get("at"))) in (int, float)
               and math.isfinite(sample.get("at_s", sample.get("at")))
               and start <= sample.get("at_s", sample.get("at")) < end]
    by_gpu = {}
    for sample in samples:
        for device in sample.get("devices", sample.get("gpu", [])):
            identity = device.get("physical_gpu_uuid")
            if identity is None or device.get("telemetry") != "available":
                continue
            row = by_gpu.setdefault(identity, {"utilization": [], "memory_used_bytes": []})
            if device.get("utilization_percent") is not None:
                row["utilization"].append(device["utilization_percent"])
            if device.get("memory_used_bytes") is not None:
                row["memory_used_bytes"].append(device["memory_used_bytes"])
    sample_times = sorted(sample.get("at_s", sample.get("at")) for sample in samples)
    gaps = [right - left for left, right in zip(sample_times, sample_times[1:])]
    available_count = len({int(sample.get("at_s", sample.get("at"))) for sample in samples
                           if sample.get("coverage_available") is True})
    return {
        "sample_count": len(samples),
        "available_sample_count": available_count,
        "expected_sample_count": expected_seconds,
        "missing_sample_count": max(0, expected_seconds - available_count),
        "coverage_fraction": available_count / expected_seconds if expected_seconds else None,
        "max_sample_gap_seconds": max(gaps) if gaps else None,
        "gpus": {gpu: {"utilization_percent": _distribution(values["utilization"]),
                        "memory_used_bytes": _distribution(values["memory_used_bytes"])}
                 for gpu, values in sorted(by_gpu.items())},
    }


def _summarize(rows, trace_meta, *, boundary=720, slo_seconds=10):
    phases = [phase["id"] for phase in trace_meta.get("phases", [])]
    models = sorted(trace_meta.get("models", {}))
    output = {}
    for phase in phases + ["all"]:
        phase_rows = [row for row in rows if phase == "all" or row.get("phase_id") == phase]
        for model in models + ["all"]:
            group = [row for row in phase_rows if model == "all" or row.get("model") == model]
            for protocol in ("json", "sse", "combined"):
                subset = [row for row in group if protocol == "combined" or
                          ("sse" if row.get("stream") else "json") == protocol]
                valid = [row for row in subset if row.get("status") == SUCCESS]
                duration = trace_meta.get("duration_s", 900)
                drain = [row for row in valid if row.get("completion_offset_s") is not None
                         and boundary <= row["completion_offset_s"] < duration]
                post_window = [row for row in valid if row.get("completion_offset_s") is not None
                               and row["completion_offset_s"] >= duration]
                active = [row for row in valid if row.get("completion_offset_s") is not None
                          and row["completion_offset_s"] < boundary]
                key = f"{phase}/{model}/{protocol}"
                within_slo = sum(1 for row in active if row.get("scheduled_latency_ms") is not None
                                 and row["scheduled_latency_ms"] <= slo_seconds * 1000)
                output[key] = {
                    "scheduled": len(subset),
                    "outcomes": {name: sum(row.get("status") == name for row in subset)
                                 for name in ("success", "error", "timeout", "rejected", "canceled", "not_submitted")},
                    "completion_latency_ms": _metric(valid, "completion_ms"),
                    "offered_latency_ms": _metric(valid, "scheduled_latency_ms"),
                    "first_text_latency_ms": _metric(valid, "first_text_ms", lambda row: row.get("stream") is True),
                    "scheduling_delay_ms": _metric(subset, "scheduling_delay_ms"),
                    "queue_wait_ms": _metric(valid, "queue_wait_ms"),
                    "slo_within_window_count": within_slo,
                    "slo_goodput_per_second": within_slo / boundary,
                    "active_valid_output_tokens": sum(row.get("completion_tokens", 0) for row in active),
                    "active_output_tokens_per_second": sum(row.get("completion_tokens", 0) for row in active) / boundary,
                    "drain_completions": len(drain),
                    "drain_output_tokens": sum(row.get("completion_tokens", 0) for row in drain),
                    "post_window_completions": len(post_window),
                }
    return output


def _routable_residency(metadata, initial):
    unknown = {"small_replicas": None, "large_replicas": None,
               "small_1_routable_seconds": None, "unproven_seconds": 720.0}
    snapshot = metadata.get("initial_snapshot")
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    workers = snapshot.get("workers", {})
    origin = metadata.get("measurement_origin_monotonic")
    snapshot_at = metadata.get("initial_snapshot_at_monotonic")
    events = metadata.get("events")
    ids = {"small-0", "small-1", "large-0"}
    if (metadata.get("event_log_complete") is not True or not isinstance(events, list)
            or snapshot.get("placement") != initial or not isinstance(workers, dict)
            or not ids.issubset(workers) or any(not isinstance(workers[key], dict)
                                               or not isinstance(workers[key].get("state"), str)
                                               for key in ids)
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in (origin, snapshot_at)) or snapshot_at > origin):
        return unknown
    ready = {key: workers[key]["state"] == "ready" for key in ids}
    members = {"small-0", "large-0"} | ({"small-1"} if initial == "B" else set())
    changes = []
    for event in events:
        if not isinstance(event, dict) or type(event.get("timestamp")) not in (int, float) \
                or not math.isfinite(event["timestamp"]):
            return unknown
        if event["timestamp"] < snapshot_at or event["timestamp"] - origin >= 720:
            continue
        name = event.get("event")
        if name in {"ready", "unready", "worker_failed", "startup_failed", "cleanup_failed",
                    "placement_drain_started", "placement_drain_completed", "generation_retired"}:
            if event.get("worker") not in ids:
                return unknown
            changes.append((event["timestamp"] - origin, event))
        elif name == "placement_committed":
            target = event.get("target")
            expected = {"small-0", "large-0"} | ({"small-1"} if target == "B" else set())
            if target not in {"D", "B"} or event.get("workers") != sorted(expected):
                return unknown
            changes.append((event["timestamp"] - origin, event))
    commits = {event.get("operation_id"): event for _, event in changes
               if event.get("event") == "placement_committed"}
    drains = {event.get("operation_id"): event for _, event in changes
              if event.get("event") == "placement_drain_started" and event.get("worker") == "small-1"}
    operations = metadata.get("operations", [])
    if any(op.get("status") == "succeeded" and (
            op.get("operation_id") not in commits or
            op.get("target") == "D" and (
                op.get("operation_id") not in drains or
                drains[op["operation_id"]]["timestamp"] > commits[op["operation_id"]]["timestamp"]))
           for op in operations):
        return unknown
    failed = {op.get("operation_id"): op for op in operations if op.get("status") != "succeeded"}
    for operation_id, drain in drains.items():
        if operation_id in commits:
            continue
        operation = failed.get(operation_id)
        terminal = operation.get("finished_at_s") if operation else None
        if (not operation or operation.get("status") != "rolled_back"
                or type(terminal) not in (int, float) or not math.isfinite(terminal)
                or not any(event.get("event") == "ready" and event.get("worker") == drain["worker"]
                           and type(event.get("generation")) is int
                           and drain["timestamp"] < event["timestamp"] <= origin + terminal
                           for _, event in changes)):
            return unknown
    changes.sort(key=lambda pair: pair[0])
    residency = {"small_replicas": 0.0, "large_replicas": 0.0,
                 "small_1_routable_seconds": 0.0, "unproven_seconds": 0.0}
    start = 0.0

    def accumulate(end):
        seconds = max(0.0, end - start)
        residency["small_replicas"] += seconds * sum(key in members and ready[key]
                                                        for key in ("small-0", "small-1"))
        residency["large_replicas"] += seconds * ("large-0" in members and ready["large-0"])
        residency["small_1_routable_seconds"] += seconds * ("small-1" in members and ready["small-1"])

    for at, event in changes:
        accumulate(max(start, at))
        start = max(start, at)
        name = event["event"]
        if name == "placement_committed":
            if any(not ready[key] for key in event["workers"]):
                return unknown
            members = set(event["workers"])
        elif name in {"ready", "unready", "worker_failed", "startup_failed", "cleanup_failed",
                      "placement_drain_started", "placement_drain_completed", "generation_retired"}:
            ready[event["worker"]] = name == "ready"
    accumulate(720.0)
    return residency


def _finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _valid_result(row, expected):
    if (not isinstance(row, dict) or expected is None
            or not _finite_nonnegative(expected.get("scheduled_offset_s"))
            or type(expected.get("max_tokens")) is not int or expected["max_tokens"] < 1 or any(
            field not in expected or field not in row or not isinstance(row[field], type(expected[field]))
            or row[field] != expected[field]
            for field in ("request_id", "model", "phase_id", "stream", "scheduled_offset_s",
                          "scenario_id", "trace_id", "model_revision"))):
        return False
    if type(row.get("status")) is not str or row["status"] not in {
            "success", "error", "timeout", "rejected", "canceled", "not_submitted"}:
        return False
    for field in ("actual_submit_offset_s", "completion_offset_s", "completion_ms",
                  "scheduled_latency_ms", "first_text_ms", "scheduling_delay_ms",
                  "queue_wait_ms", "first_text_offset_s"):
        if row.get(field) is not None and not _finite_nonnegative(row[field]):
            return False
    if row.get("completion_tokens") is not None and (
            type(row["completion_tokens"]) is not int or not 0 <= row["completion_tokens"] <= expected["max_tokens"]):
        return False
    submitted = row.get("actual_submit_offset_s")
    finished = row.get("completion_offset_s")
    if submitted is not None and submitted < row["scheduled_offset_s"]:
        return False
    if (row["status"] == "not_submitted") != (submitted is None):
        return False
    if finished is not None and (submitted is None or finished < submitted):
        return False
    if row["status"] == SUCCESS and (finished is None or row.get("completion_ms") is None
                                     or row.get("scheduled_latency_ms") is None
                                     or type(row.get("completion_tokens")) is not int):
        return False
    if row.get("queue_wait_ms") is not None:
        lifetime_ms = (finished - submitted) * 1000 if finished is not None else row.get("completion_ms")
        if lifetime_ms is not None and row["queue_wait_ms"] > lifetime_ms + 2:
            return False
    for metric, timestamp, start in (
            ("completion_ms", finished, submitted),
            ("scheduled_latency_ms", finished, row["scheduled_offset_s"]),
            ("scheduling_delay_ms", submitted, row["scheduled_offset_s"]),
            ("first_text_ms", row.get("first_text_offset_s"), submitted)):
        value = row.get(metric)
        if value is not None and (timestamp is None or start is None
                                  or abs(value - (timestamp - start) * 1000) > 2):
            return False
    first_text = row.get("first_text_offset_s")
    if (first_text is not None and (row.get("first_text_ms") is None or submitted is None
                                    or first_text < submitted or finished is not None and first_text > finished)):
        return False
    return True


def _valid_resource_samples(samples, hardware):
    if not isinstance(samples, list):
        return False
    identified = hardware.get("devices") if isinstance(hardware, dict) else None
    expected = {device[0] for device in identified if isinstance(device, (list, tuple))
                and len(device) == 2 and isinstance(device[0], str)} if isinstance(identified, list) else set()
    for sample in samples:
        if not isinstance(sample, dict) or not _finite_nonnegative(sample.get("at_s", sample.get("at"))):
            return False
        devices = sample.get("devices", sample.get("gpu", []))
        if not isinstance(devices, list) or type(sample.get("coverage_available")) is not bool:
            return False
        identities = []
        for device in devices:
            if (not isinstance(device, dict)
                    or not isinstance(device.get("physical_gpu_uuid"), str)
                    or device["physical_gpu_uuid"] not in expected):
                return False
            identities.append(device["physical_gpu_uuid"])
            utilization = device.get("utilization_percent")
            memory = device.get("memory_used_bytes")
            if (utilization is not None and (not _finite_nonnegative(utilization) or utilization > 100)
                    or memory is not None and not _finite_nonnegative(memory)):
                return False
            if device.get("telemetry") == "available":
                if utilization is None or memory is None:
                    return False
            elif device.get("telemetry") != "unavailable" or utilization is not None or memory is not None:
                return False
        if len(identities) != len(set(identities)):
            return False
        available = (len(expected) == len(identified) == len(devices) == 2
                     and set(identities) == expected
                     and all(device.get("telemetry") == "available" for device in devices))
        if sample["coverage_available"] != available:
            return False
    return True


def compare_runs(groups, trace_meta):
    """Return a diagnostic report even when the nine-run comparison is ineligible."""
    reasons = []
    loaded = {policy: [] for policy in POLICIES}
    identity = None
    if not isinstance(trace_meta, dict):
        trace_meta = {}
        reasons.append("trace metadata is not an object")
    records = trace_meta.get("records", [])
    if not isinstance(records, list):
        records = []
        reasons.append("trace metadata contains invalid request identities")
    trace_rows = {row["request_id"]: row for row in records if isinstance(row, dict)
                  and isinstance(row.get("request_id"), str)}
    if (len(trace_rows) != len(records) or any(
            not isinstance(row.get("request_id"), str) or not _finite_nonnegative(row.get("scheduled_offset_s"))
            or type(row.get("max_tokens")) is not int or row["max_tokens"] < 1
            or any(field not in row for field in ("model", "phase_id", "stream", "scenario_id",
                                                   "trace_id", "model_revision"))
            for row in trace_rows.values())):
        reasons.append("trace metadata contains invalid or duplicate request identities")
    for policy in POLICIES:
        if len(groups.get(policy, ())) != 3:
            reasons.append(f"{policy}: expected exactly three block result files")
        for block, path in enumerate(groups.get(policy, ()), start=1):
            try:
                rows, meta = _load(path)
            except (OSError, ValueError, json.JSONDecodeError):
                reasons.append(f"{policy} block {block}: result or metadata unreadable")
                loaded[policy].append(([], {}))
                continue
            if not isinstance(rows, list) or any(not isinstance(row, dict)
                                                 or not isinstance(row.get("request_id"), str) for row in rows):
                reasons.append(f"{policy} block {block}: invalid result evidence")
                rows = []
            if not isinstance(meta, dict):
                reasons.append(f"{policy} block {block}: run metadata is not an object")
                meta = {}
            events = meta.get("events", [])
            if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
                reasons.append(f"{policy} block {block}: invalid event evidence")
                meta["events"] = []
            if meta.get("policy") != policy or meta.get("block") != block:
                reasons.append(f"{policy} block {block}: policy/block metadata mismatch")
            if meta.get("trace_id") != trace_meta.get("trace_id"):
                reasons.append(f"{policy} block {block}: trace_id mismatch")
            for field in ("trace_sha256", "trace_metadata_sha256"):
                if not trace_meta.get(field) or meta.get(field) != trace_meta[field]:
                    reasons.append(f"{policy} block {block}: {field} does not match supplied trace")
            if meta.get("complete") is not True:
                reasons.append(f"{policy} block {block}: run incomplete")
            if any(row.get("error_code") == "trace_window_exhausted" or
                   row.get("status") == SUCCESS and type(row.get("completion_offset_s")) in (int, float)
                   and row["completion_offset_s"] >= 900 for row in rows):
                reasons.append(f"{policy} block {block}: trace window exceeded")
            if meta.get("client_limited") is True:
                reasons.append(f"{policy} block {block}: replay client limited")
            for field in IDENTITY_FIELDS:
                value = meta.get(field)
                if value is None:
                    reasons.append(f"{policy} block {block}: missing {field}")
                elif identity is None:
                    identity = {field: value}
                elif field in identity and identity[field] != value:
                    reasons.append(f"{policy} block {block}: mismatched {field}")
                else:
                    identity[field] = value
            expected_ids = set(trace_rows)
            observed_ids = [row.get("request_id") for row in rows]
            if expected_ids and (len(observed_ids) != len(expected_ids) or set(observed_ids) != expected_ids):
                reasons.append(f"{policy} block {block}: scheduled request identity coverage mismatch")
            if len(observed_ids) != len(set(observed_ids)):
                reasons.append(f"{policy} block {block}: duplicate request results")
            if any(row.get("status") == SUCCESS and not row.get("server_request_id")
                   for row in rows):
                reasons.append(f"{policy} block {block}: successful response missing gateway request identity")
            if any(not _valid_result(row, trace_rows.get(row.get("request_id")))
                   for row in rows):
                reasons.append(f"{policy} block {block}: invalid or mismatched result evidence")
                rows = []
            if not _valid_resource_samples(meta.get("resource_samples", []),
                                           meta.get("observed_hardware_identity")):
                reasons.append(f"{policy} block {block}: invalid resource telemetry")
                meta["resource_samples"] = []
            operations = meta.get("operations", [])
            if (not isinstance(operations, list) or any(not isinstance(op, dict) for op in operations)):
                reasons.append(f"{policy} block {block}: invalid operation evidence")
                meta["operations"] = []
            elif any(any(op.get(field) is not None and not _finite_nonnegative(op[field])
                         for field in ("started_at_s", "finished_at_s")) or
                     (op.get("started_at_s") is None) != (op.get("finished_at_s") is None) or
                     op.get("started_at_s") is not None and op.get("finished_at_s") is not None
                     and op["finished_at_s"] < op["started_at_s"] for op in operations):
                reasons.append(f"{policy} block {block}: invalid operation timing")
            loaded[policy].append((rows, meta))
    if not trace_meta.get("trace_id"):
        reasons.append("trace metadata missing trace_id")
    if not trace_meta.get("records"):
        reasons.append("trace metadata missing scheduled request identities")

    summaries = {}
    for policy in POLICIES:
        summaries[policy] = []
        for block, (rows, meta) in enumerate(loaded[policy], start=1):
            telemetry = _resource_summary(meta)
            if telemetry["available_sample_count"] < 684:
                reasons.append(f"{policy} block {block}: active GPU telemetry below 95% coverage")
            telemetry["drain"] = _resource_summary(meta, 720, 900)
            summaries[policy].append({"arm": meta, "metrics": _summarize(rows, trace_meta),
                                      "resource_telemetry": telemetry})
    blocks = []
    for index in range(3):
        block = {policy: summaries[policy][index] for policy in POLICIES
                 if index < len(summaries[policy])}
        deltas = {}
        transition_disruption = []
        if len(block) == 3:
            adaptive_meta = block["adaptive"]["arm"]
            adaptive_rows = loaded["adaptive"][index][0]
            for operation in adaptive_meta.get("operations", []):
                start, end = operation.get("started_at_s"), operation.get("finished_at_s")
                if (not all(type(value) in (int, float) and math.isfinite(value)
                            for value in (start, end)) or end < start):
                    continue
                def operation_window(rows):
                    selected = []
                    possible_overlap = 0
                    for row in rows:
                        submitted = row.get("actual_submit_offset_s")
                        if type(submitted) not in (int, float) or not math.isfinite(submitted) or submitted > end:
                            continue
                        finished = row.get("completion_offset_s")
                        known_finish = (type(finished) in (int, float) and math.isfinite(finished)
                                        and finished >= submitted)
                        if submitted >= start or known_finish and finished >= start:
                            selected.append(row)
                        elif not known_finish:
                            possible_overlap += 1
                    completed = [row for row in selected if row.get("status") == SUCCESS]
                    return {"requests": len(selected),
                            "missing_completion_time": sum(
                                type(row.get("completion_offset_s")) not in (int, float)
                                or not math.isfinite(row["completion_offset_s"])
                                or row["completion_offset_s"] < row["actual_submit_offset_s"]
                                for row in selected),
                            "possible_overlap_missing_completion_time": possible_overlap,
                            "outcomes": {status: sum(row.get("status") == status for row in selected)
                                         for status in ("success", "error", "timeout", "rejected", "canceled", "not_submitted")},
                            "completion_latency_ms": _metric(completed, "completion_ms")}
                transition_disruption.append({
                    "operation_id": operation.get("operation_id"), "source": operation.get("source"),
                    "target": operation.get("target"), "started_at_s": start, "finished_at_s": end,
                    "adaptive": operation_window(adaptive_rows),
                    "static_d": operation_window(loaded["static-d"][index][0]),
                    "static_b": operation_window(loaded["static-b"][index][0]),
                })
            for key, adaptive in block["adaptive"]["metrics"].items():
                deltas[key] = {}
                for baseline in ("static-d", "static-b"):
                    base = block[baseline]["metrics"][key]
                    for metric in ("slo_goodput_per_second", "active_output_tokens_per_second"):
                        deltas[key][f"adaptive_minus_{baseline}_{metric}"] = (
                            adaptive[metric] - base[metric])
                    for metric in ("completion_latency_ms", "offered_latency_ms",
                                   "first_text_latency_ms", "queue_wait_ms"):
                        lhs = adaptive[metric]["p50"]
                        rhs = base[metric]["p50"]
                        deltas[key][f"adaptive_minus_{baseline}_{metric}_p50"] = (
                            lhs - rhs if lhs is not None and rhs is not None else None)
        placement_residency = {}
        for policy, arm in block.items():
            metadata = arm["arm"]
            initial = "B" if policy == "static-b" else "D"
            residency = _routable_residency(metadata, initial)
            if residency["small_replicas"] is None:
                reasons.append(f"{policy} block {index + 1}: routability unproven")
            process_events = metadata.get("events", [])
            retired = {(event.get("worker"), event.get("generation")): event.get("timestamp")
                       for event in process_events if event.get("event") == "generation_retired"
                       and event.get("termination_proven") is True}
            worker_residency = []
            owned_events = [event for event in process_events if event.get("event") == "process_owned"
                            and event.get("ownership_proven") is True]
            for event in owned_events:
                key = (event.get("worker"), event.get("generation"))
                terminal = retired.get(key)
                worker_residency.append({"worker": key[0], "generation": key[1],
                                         "duration_seconds": terminal - event["timestamp"] if isinstance(terminal, (int, float)) else None,
                                         "retirement_proven": isinstance(terminal, (int, float))})
            placement_residency[policy] = {**residency, "worker_process_residency": worker_residency}
        blocks.append({"block": index + 1, "arms": block, "descriptive_deltas": deltas,
                       "transition_disruption": transition_disruption,
                       "routable_replica_seconds": placement_residency})
    return {
        "schema_version": 1,
        "comparison_eligible": not reasons,
        "eligibility_reasons": sorted(set(reasons)),
        "interpretation": "Descriptive matched blocks; no automatic winner or pooled independence claim.",
        "trace_id": trace_meta.get("trace_id"),
        "boundary_s": 720,
        "slo_seconds": 10,
        "blocks": blocks,
        "arms": summaries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--static-d", nargs=3, required=True, metavar="RESULT")
    parser.add_argument("--static-b", nargs=3, required=True, metavar="RESULT")
    parser.add_argument("--adaptive", nargs=3, required=True, metavar="RESULT")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    trace_path = Path(args.trace)
    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta_path = trace_path.with_suffix(".meta.json")
    trace_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(trace_meta, dict):
        trace_meta = {}
    trace_meta["records"] = records
    trace_meta["trace_sha256"] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    trace_meta["trace_metadata_sha256"] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    report = compare_runs({"static-d": args.static_d, "static-b": args.static_b,
                           "adaptive": args.adaptive}, trace_meta)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(json.dumps({"output": str(output), "comparison_eligible": report["comparison_eligible"],
                      "reasons": report["eligibility_reasons"]}))
    return 0 if report["comparison_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
