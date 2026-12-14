"""Compare three matched blocks of static-D, static-B, and adaptive D/B runs."""

import argparse
import json
import math
from pathlib import Path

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


def _resource_summary(metadata):
    samples = metadata.get("resource_samples", [])
    expected_seconds = metadata.get("replay_settings", {}).get("duration_s", 900)
    by_gpu = {}
    for sample in samples:
        for device in sample.get("devices", sample.get("gpu", [])):
            identity = device.get("physical_gpu_uuid")
            if identity is None:
                continue
            row = by_gpu.setdefault(identity, {"utilization": [], "memory_used_bytes": []})
            if device.get("utilization_percent") is not None:
                row["utilization"].append(device["utilization_percent"])
            if device.get("memory_used_bytes") is not None:
                row["memory_used_bytes"].append(device["memory_used_bytes"])
    sample_times = sorted(sample.get("at_s", sample.get("at")) for sample in samples
                          if isinstance(sample.get("at_s", sample.get("at")), (int, float)))
    gaps = [right - left for left, right in zip(sample_times, sample_times[1:])]
    available_count = sum(sample.get("coverage_available") is True for sample in samples)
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
                output[key] = {
                    "scheduled": len(subset),
                    "outcomes": {name: sum(row.get("status") == name for row in subset)
                                 for name in ("success", "error", "timeout", "rejected", "canceled", "not_submitted")},
                    "completion_latency_ms": _metric(valid, "completion_ms"),
                    "offered_latency_ms": _metric(valid, "scheduled_latency_ms"),
                    "first_text_latency_ms": _metric(valid, "first_text_ms", lambda row: row.get("stream") is True),
                    "scheduling_delay_ms": _metric(subset, "scheduling_delay_ms"),
                    "queue_wait_ms": _metric(valid, "queue_wait_ms"),
                    "slo_goodput": sum(1 for row in active if row.get("scheduled_latency_ms") is not None
                                        and row["scheduled_latency_ms"] <= slo_seconds * 1000),
                    "active_valid_output_tokens": sum(row.get("completion_tokens", 0) for row in active),
                    "active_output_tokens_per_second": sum(row.get("completion_tokens", 0) for row in active) / boundary,
                    "drain_completions": len(drain),
                    "drain_output_tokens": sum(row.get("completion_tokens", 0) for row in drain),
                    "post_window_completions": len(post_window),
                }
    return output


def compare_runs(groups, trace_meta):
    """Return a diagnostic report even when the nine-run comparison is ineligible."""
    reasons = []
    loaded = {policy: [] for policy in POLICIES}
    identity = None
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
            if meta.get("policy") != policy or meta.get("block") != block:
                reasons.append(f"{policy} block {block}: policy/block metadata mismatch")
            if meta.get("trace_id") != trace_meta.get("trace_id"):
                reasons.append(f"{policy} block {block}: trace_id mismatch")
            if meta.get("complete") is not True:
                reasons.append(f"{policy} block {block}: run incomplete")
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
            expected_ids = {row.get("request_id") for row in trace_meta.get("records", [])}
            observed_ids = [row.get("request_id") for row in rows]
            if expected_ids and (len(observed_ids) != len(expected_ids) or set(observed_ids) != expected_ids):
                reasons.append(f"{policy} block {block}: scheduled request identity coverage mismatch")
            if len(observed_ids) != len(set(observed_ids)):
                reasons.append(f"{policy} block {block}: duplicate request results")
            if any(row.get("status") == SUCCESS and not row.get("server_request_id")
                   for row in rows):
                reasons.append(f"{policy} block {block}: successful response missing gateway request identity")
            if any(row.get("status") not in {"success", "error", "timeout", "rejected",
                                              "canceled", "not_submitted"} for row in rows):
                reasons.append(f"{policy} block {block}: unknown result outcome")
            loaded[policy].append((rows, meta))
    if not trace_meta.get("trace_id"):
        reasons.append("trace metadata missing trace_id")
    if not trace_meta.get("records"):
        reasons.append("trace metadata missing scheduled request identities")

    summaries = {}
    for policy in POLICIES:
        summaries[policy] = []
        for rows, meta in loaded[policy]:
            summaries[policy].append({"arm": meta, "metrics": _summarize(rows, trace_meta),
                                      "resource_telemetry": _resource_summary(meta)})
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
                if not all(isinstance(value, (int, float)) for value in (start, end)) or end < start:
                    continue
                def operation_window(rows):
                    selected = [row for row in rows if isinstance(row.get("actual_submit_offset_s"), (int, float))
                                and start <= row["actual_submit_offset_s"] <= end]
                    completed = [row for row in selected if row.get("status") == SUCCESS]
                    return {"requests": len(selected),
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
                    for metric in ("slo_goodput", "active_output_tokens_per_second"):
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
            history = [(0.0, initial)]
            for op in metadata.get("operations", []):
                committed = op.get("committed_at_s")
                if op.get("status") == "succeeded" and isinstance(committed, (int, float)):
                    history.append((committed, op.get("target")))
            history.sort(key=lambda item: item[0])
            residency = {"small_replicas": 0.0, "large_replicas": 0.0,
                         "small_1_routable_seconds": 0.0}
            for position, (start, placement) in enumerate(history):
                end = min(720.0, history[position + 1][0] if position + 1 < len(history) else 720.0)
                seconds = max(0.0, end - max(0.0, start))
                small_replicas = 2 if placement == "B" else 1
                residency["small_replicas"] += seconds * small_replicas
                residency["large_replicas"] += seconds
                if placement == "B":
                    residency["small_1_routable_seconds"] += seconds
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
    trace_meta["records"] = records
    report = compare_runs({"static-d": args.static_d, "static-b": args.static_b,
                           "adaptive": args.adaptive}, trace_meta)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "comparison_eligible": report["comparison_eligible"],
                      "reasons": report["eligibility_reasons"]}))
    return 0 if report["comparison_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
