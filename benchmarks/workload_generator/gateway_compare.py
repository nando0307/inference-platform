"""Compare three matched Python/Rust gateway replay pairs descriptively."""

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from math import isfinite
from pathlib import Path

RESULT_STATUSES = (
    "success",
    "error",
    "rejected",
    "canceled",
    "timeout",
    "not_submitted",
)
STATUSES = (*RESULT_STATUSES, "invalid_result")
SIDES = ("python", "rust")


def _parse_json(raw):
    nonfinite = False

    def mark(value):
        nonlocal nonfinite
        nonfinite = True
        return f"<nonfinite:{value}>"

    def number(value):
        parsed = float(value)
        return parsed if isfinite(parsed) else mark(value)

    value = json.loads(raw, parse_constant=mark, parse_float=number)
    return value, nonfinite


def _jsonl(path):
    rows = []
    nonfinite = False
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row, invalid = _parse_json(line)
                    rows.append(row)
                    nonfinite |= invalid
                except ValueError as error:
                    raise ValueError(
                        f"Invalid JSONL at {path}:{line_number}."
                    ) from error
    return rows, nonfinite


def _sidecar(path):
    return _parse_json(Path(path).with_suffix(".run.json").read_text(encoding="utf-8"))


def _dist(values):
    values = sorted(
        value
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    if not values:
        return {"n": 0, "p50": None, "p95": None, "p99": None}

    def quantile(q):
        index = round((len(values) - 1) * q)
        return values[index]

    return {
        "n": len(values),
        "p50": quantile(0.50),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
    }


def _hex_digest(value, size=64):
    return (
        isinstance(value, str)
        and len(value) == size
        and all(char in "0123456789abcdef" for char in value)
    )


def _runtime_manifest(metadata):
    value = metadata.get("server_runtime_manifest")
    return value if isinstance(value, dict) else {}


def _gateway_runtime(metadata):
    value = _runtime_manifest(metadata).get("gateway")
    return value if isinstance(value, dict) else {}


def _runtime_versions_valid(manifest, side):
    if not isinstance(manifest, dict) or side not in SIDES:
        return False
    worker = manifest.get("worker")
    gateway = manifest.get("gateway")
    runtime = gateway.get(side) if isinstance(gateway, dict) else None
    hardware = manifest.get("hardware")
    fields = ("python", "fastapi", "uvicorn") if side == "python" else ("rustc",)
    return (
        isinstance(worker, dict)
        and isinstance(runtime, dict)
        and isinstance(worker.get("python"), str)
        and bool(worker["python"])
        and all(isinstance(runtime.get(key), str) and runtime[key] for key in fields)
        and (side != "rust" or _hex_digest(runtime.get("release_binary_sha256")))
        and (
            not isinstance(hardware, dict)
            or hardware.get("kind") != "two-t4"
            or all(
                isinstance(worker.get(key), str) and worker[key]
                for key in ("torch", "vllm", "cuda")
            )
        )
    )


def _number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _matches_elapsed(milliseconds, start, end):
    return abs((end - start) * 1000 - milliseconds) <= 5


def _read_run(path, expected_implementation, trace, time_scale):
    meta, meta_nonfinite = _sidecar(path)
    rows, rows_nonfinite = _jsonl(path)
    if not isinstance(meta, dict):
        return {
            "path": str(path),
            "metadata": {},
            "raw_metadata": meta,
            "rows": {},
            "raw_rows": rows,
            "result_count": len(rows),
            "missing_count": len(trace),
            "reasons": ["run_metadata_not_object"]
            + (["nonfinite_artifact"] if meta_nonfinite or rows_nonfinite else []),
        }
    reasons = ["nonfinite_artifact"] if meta_nonfinite or rows_nonfinite else []
    if meta.get("implementation") != expected_implementation:
        reasons.append("implementation_label_mismatch")
    if meta.get("pair_number") not in (1, 2, 3):
        reasons.append("invalid_pair_number")
    if not _hex_digest(meta.get("source_commit"), 40):
        reasons.append("source_commit_missing_or_invalid")
    if not _hex_digest(meta.get("serving_config_sha256")):
        reasons.append("serving_config_hash_missing_or_invalid")
    expected_by_id = {row["request_id"]: row for row in trace}
    expected_ids = set(expected_by_id)
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            reasons.append("invalid_result_object")
            continue
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            reasons.append("invalid_result_request_identity")
            continue
        if request_id not in expected_ids:
            reasons.append("unknown_request_identity")
            continue
        if request_id in indexed:
            reasons.append("duplicate_request_identity")
            continue
        expected = expected_by_id.get(request_id)
        invalid_row = False
        for field in (
            "model",
            "model_revision",
            "trace_id",
            "scenario_id",
            "phase_id",
            "scheduled_offset_s",
            "stream",
        ):
            if expected is None or row.get(field) != expected.get(field):
                reasons.append(f"result_{field}_mismatch")
                invalid_row = True
        if (
            row.get("result_schema_version") != 2
            or row.get("status") not in RESULT_STATUSES
        ):
            reasons.append("invalid_result_status_or_schema")
            invalid_row = True
        scheduled = expected["scheduled_offset_s"] / time_scale
        submitted = row.get("actual_submit_offset_s")
        delay = row.get("scheduling_delay_ms")
        first_ms = row.get("first_text_ms")
        first_offset = row.get("first_text_offset_s")
        if (
            not _number(row.get("scheduled_arrival_offset_s"))
            or abs(row["scheduled_arrival_offset_s"] - scheduled) > 0.005
            or (
                row.get("status") == "not_submitted"
                and (submitted is not None or delay is not None)
            )
            or (
                row.get("status") != "not_submitted"
                and (
                    not _number(submitted)
                    or not _number(delay)
                    or not _matches_elapsed(delay, scheduled, submitted)
                )
            )
            or (first_ms is None) != (first_offset is None)
            or (
                first_ms is not None
                and (
                    not expected["stream"]
                    or not _number(first_ms)
                    or not _number(first_offset)
                    or not _number(submitted)
                    or first_offset < submitted
                    or not _matches_elapsed(first_ms, submitted, first_offset)
                )
            )
        ):
            reasons.append("invalid_result_timing")
            invalid_row = True
        if row.get("status") == "success":
            completed = row.get("completion_offset_s")
            elapsed = row.get("completion_ms")
            prompt, output, total = (
                row.get(field)
                for field in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            if (
                row.get("http_status") != 200
                or "error_code" not in row
                or row["error_code"] is not None
                or not all(_number(value) for value in (elapsed, completed, submitted))
                or completed < submitted
                or not _matches_elapsed(elapsed, submitted, completed)
                or (
                    first_offset is not None
                    and (not _number(first_offset) or first_offset > completed)
                )
                or not all(
                    type(value) is int and value >= 0
                    for value in (prompt, output, total)
                )
                or total != prompt + output
                or output > expected["max_tokens"]
                or (
                    expected.get("actual_prompt_tokens") is not None
                    and prompt != expected["actual_prompt_tokens"]
                )
            ):
                reasons.append("invalid_success_result_metrics")
                invalid_row = True
        elif (
            row.get("completion_ms") is not None
            or row.get("completion_offset_s") is not None
        ):
            reasons.append("invalid_failure_result_metrics")
            invalid_row = True
        indexed_row = {
            key: value for key, value in row.items() if key != "_comparison_status"
        }
        if invalid_row:
            indexed_row["_comparison_status"] = "invalid_result"
        indexed[request_id] = indexed_row
    missing = len(expected_ids - set(indexed))
    if missing:
        reasons.append("missing_request_results")
    incomplete_reason = meta.get("incomplete_reason")
    if meta.get("complete") is not True:
        reasons.append(
            incomplete_reason
            if isinstance(incomplete_reason, str) and incomplete_reason
            else "run_incomplete"
        )
    if incomplete_reason is not None and (
        not isinstance(incomplete_reason, str) or not incomplete_reason
    ):
        reasons.append("invalid_incomplete_reason")
    if meta.get("complete") is True and incomplete_reason is not None:
        reasons.append("complete_run_has_incomplete_reason")
    if meta.get("status") != (
        "complete" if meta.get("complete") is True else "incomplete"
    ):
        reasons.append("run_status_inconsistent")
    if meta.get("complete") is not True and not meta.get("incomplete_reason"):
        reasons.append("incomplete_reason_missing")
    endpoint_snapshots = meta.get("endpoint_snapshots")
    if not isinstance(endpoint_snapshots, dict):
        endpoint_snapshots = {}
        reasons.append("endpoint_snapshots_invalid")
    if endpoint_snapshots.get("pre_ready") is not True:
        reasons.append("pre_replay_readiness_missing")
    if endpoint_snapshots.get("post_ready") is not True:
        reasons.append("post_replay_readiness_missing")
    if endpoint_snapshots.get("post_ownership_clear") is not True:
        reasons.append("post_replay_ownership_not_clear")
    if meta.get("post_ownership_clear") is not endpoint_snapshots.get(
        "post_ownership_clear"
    ):
        reasons.append("post_ownership_status_inconsistent")
    for phase in ("pre", "post"):
        snapshot = endpoint_snapshots.get(phase)
        if not isinstance(snapshot, dict):
            reasons.append(f"{phase}_endpoint_snapshot_missing_or_invalid")
            continue
        for endpoint in ("health", "ready", "metrics"):
            observation = snapshot.get(endpoint)
            if (
                not isinstance(observation, dict)
                or observation.get("status_code") != 200
                or not isinstance(observation.get("body"), dict)
            ):
                reasons.append(f"{phase}_{endpoint}_snapshot_missing_or_invalid")
        metrics = snapshot.get("metrics")
        body = metrics.get("body") if isinstance(metrics, dict) else None
        if (
            not isinstance(body, dict)
            or not isinstance(body.get("models"), dict)
            or not body["models"]
            or not isinstance(body.get("workers"), dict)
            or not body["workers"]
        ):
            reasons.append(f"{phase}_metrics_snapshot_missing_or_invalid")
    runtime = meta.get("observed_runtime")
    packages = runtime.get("packages") if isinstance(runtime, dict) else None
    if (
        not isinstance(runtime, dict)
        or any(
            not isinstance(runtime.get(key), str) or not runtime[key]
            for key in ("platform", "architecture", "python")
        )
        or "rustc" not in runtime
        or not isinstance(packages, dict)
        or any(
            key not in packages
            or (
                packages[key] is not None
                and (not isinstance(packages[key], str) or not packages[key])
            )
            for key in ("httpx", "fastapi", "uvicorn", "torch", "vllm")
        )
        or not isinstance(packages.get("httpx"), str)
        or not packages["httpx"]
    ):
        reasons.append("observed_runtime_missing_or_invalid")
    warmups = endpoint_snapshots.get("warmups", [])
    if not isinstance(warmups, list):
        warmups = []
        reasons.append("warmup_metadata_invalid")
    if any(
        not isinstance(row, dict)
        or not isinstance(row.get("model"), str)
        or row.get("status") != "success"
        or row.get("http_status") != 200
        for row in warmups
    ):
        reasons.append("warmup_metadata_invalid")
    counts = Counter(
        row["model"]
        for row in warmups
        if isinstance(row, dict)
        and isinstance(row.get("model"), str)
        and row.get("status") == "success"
        and row.get("http_status") == 200
    )
    revisions = meta.get("declared_model_revisions")
    if not isinstance(revisions, dict):
        reasons.append("declared_model_revisions_invalid")
        revisions = {}
    if not revisions or any(counts[model] != 3 for model in revisions):
        reasons.append("required_three_per_model_warmups_missing")
    if meta.get("client_limited") is True or any(
        isinstance(row, dict) and row.get("status") == "not_submitted" for row in rows
    ):
        reasons.append("client_limited")
    return {
        "path": str(path),
        "metadata": meta,
        "rows": indexed,
        "raw_rows": rows,
        "result_count": len(rows),
        "missing_count": missing,
        "reasons": sorted(set(reasons)),
    }


def _summary(
    members,
    trace_by_id,
    active_end,
    duration_end,
    time_scale=1.0,
    active_duration=None,
    complete=True,
    phase_end=None,
):
    if phase_end is None:
        phase_end = active_end
    status_counts = Counter()
    for sample in members:
        row = sample.get("row")
        status_counts[
            (row.get("_comparison_status") or row.get("status")) if row else "missing"
        ] += 1
    successes = [
        sample
        for sample in members
        if (sample.get("row") or {}).get(
            "_comparison_status", (sample.get("row") or {}).get("status")
        )
        == "success"
    ]
    completion = [sample["row"].get("completion_ms") for sample in successes]
    offered = []
    first_text = [
        sample["row"]["first_text_ms"]
        for sample in members
        if sample.get("row") is not None
        and sample["row"].get("_comparison_status") != "invalid_result"
        and trace_by_id[sample["request_id"]].get("stream")
        and sample["row"].get("first_text_ms") is not None
    ]
    scheduling = []
    per_request_tps = []
    goodput = 0
    drain_success = 0
    verified_tokens = 0
    active_tokens = 0
    drain_tokens = 0
    after_window_successes = 0
    active_successes = 0
    for sample in members:
        row = sample.get("row")
        if (
            row
            and row.get("_comparison_status") != "invalid_result"
            and row.get("scheduling_delay_ms") is not None
        ):
            scheduling.append(row["scheduling_delay_ms"])
    for sample in successes:
        row = sample["row"]
        record = trace_by_id[sample["request_id"]]
        submitted = row.get("actual_submit_offset_s")
        completed = row.get("completion_offset_s")
        scheduled = record["scheduled_offset_s"] / time_scale
        if submitted is not None and completed is not None:
            offered.append((completed - scheduled) * 1000)
        output = row.get("completion_tokens")
        latency = row.get("completion_ms")
        if isinstance(output, int) and latency and latency > 0:
            per_request_tps.append(output * 1000 / latency)
        if isinstance(output, int):
            verified_tokens += output
        if (
            completed is not None
            and duration_end is not None
            and completed > duration_end
        ):
            after_window_successes += 1
        elif (
            completed is not None and active_end is not None and completed >= active_end
        ):
            drain_success += 1
            if isinstance(output, int):
                drain_tokens += output
        elif (
            completed is not None
            and phase_end is not None
            and scheduled < phase_end
            and completed < phase_end
            and completed - scheduled <= 10 / time_scale
        ):
            goodput += 1
            if isinstance(output, int):
                active_tokens += output
        elif (
            completed is not None
            and phase_end is not None
            and completed < phase_end
            and isinstance(output, int)
        ):
            active_tokens += output
        if completed is not None and phase_end is not None and completed < phase_end:
            active_successes += 1
    if active_duration is None:
        active_duration = active_end
    rates_available = complete and all(
        sample.get("row") is not None
        and sample["row"].get("_comparison_status") != "invalid_result"
        for sample in members
    )
    return {
        "scheduled_requests": len(members),
        "outcomes": {key: status_counts[key] for key in (*STATUSES, "missing")},
        "completion_latency_ms": _dist(completion),
        "offered_latency_ms": _dist(offered),
        "streamed_first_text_latency_ms": _dist(first_text),
        "scheduling_delay_ms": _dist(scheduling),
        "successful_output_tokens_per_second_per_request": _dist(per_request_tps),
        "active_slo_goodput": {
            "slo_seconds": 10,
            "completed_within_slo_before_boundary": goodput
            if rates_available and active_end is not None
            else None,
            "active_window_seconds": active_duration,
            "requests_per_second": goodput / active_duration
            if rates_available and active_duration
            else None,
        },
        "drain_period_successes": drain_success
        if rates_available and active_end is not None and duration_end is not None
        else None,
        "active_output_tokens_per_second": active_tokens / active_duration
        if rates_available and active_duration and active_successes
        else None,
        "drain_period_output_tokens": drain_tokens
        if rates_available and drain_success
        else None,
        "drain_period_output_tokens_per_second": drain_tokens
        / (duration_end - active_end)
        if rates_available and drain_success and duration_end > active_end
        else None,
        "completed_after_observation_window": after_window_successes
        if rates_available and duration_end is not None
        else None,
        "verified_output_tokens_in_run": verified_tokens
        if rates_available and successes
        else None,
    }


def _delta(candidate, baseline):
    fields = (
        "completion_latency_ms",
        "offered_latency_ms",
        "streamed_first_text_latency_ms",
        "scheduling_delay_ms",
        "successful_output_tokens_per_second_per_request",
    )
    result = {
        field: {
            q: candidate[field][q] - baseline[field][q]
            if candidate[field][q] is not None and baseline[field][q] is not None
            else None
            for q in ("p50", "p95", "p99")
        }
        for field in fields
    }
    result["active_slo_goodput_requests_per_second"] = (
        candidate["active_slo_goodput"]["requests_per_second"]
        - baseline["active_slo_goodput"]["requests_per_second"]
        if candidate["active_slo_goodput"]["requests_per_second"] is not None
        and baseline["active_slo_goodput"]["requests_per_second"] is not None
        else None
    )
    for field in (
        "active_output_tokens_per_second",
        "drain_period_output_tokens_per_second",
    ):
        result[field] = (
            candidate[field] - baseline[field]
            if candidate[field] is not None and baseline[field] is not None
            else None
        )
    return result


def compare_gateway_pairs(trace_path, python_paths, rust_paths):
    if len(python_paths) != 3 or len(rust_paths) != 3:
        raise ValueError(
            "Provide exactly three Python and three Rust replay result files."
        )
    raw_trace_rows, rows_nonfinite = _jsonl(trace_path)
    trace_meta_path = Path(trace_path).with_suffix(".meta.json")
    raw_trace_meta, meta_nonfinite = _parse_json(
        trace_meta_path.read_text(encoding="utf-8")
    )
    trace_meta = raw_trace_meta if isinstance(raw_trace_meta, dict) else {}
    trace_hash = hashlib.sha256(Path(trace_path).read_bytes()).hexdigest()
    metadata_hash = hashlib.sha256(trace_meta_path.read_bytes()).hexdigest()
    reasons = ["trace:nonfinite_artifact"] if rows_nonfinite or meta_nonfinite else []
    if not isinstance(raw_trace_meta, dict):
        reasons.append("trace:metadata_not_object")
    if trace_meta.get("trace_schema_version") != 1 or trace_meta.get(
        "request_count"
    ) != len(raw_trace_rows):
        reasons.append("trace:metadata_inconsistent")
    trace_rows = []
    for row in raw_trace_rows:
        if (
            not isinstance(row, dict)
            or row.get("trace_schema_version") != 1
            or any(
                not isinstance(row.get(field), str) or not row[field]
                for field in (
                    "request_id",
                    "trace_id",
                    "scenario_id",
                    "phase_id",
                    "model",
                    "model_revision",
                )
            )
            or type(row.get("stream")) is not bool
            or not _number(row.get("scheduled_offset_s"))
            or type(row.get("max_tokens")) is not int
            or row["max_tokens"] < 0
        ):
            reasons.append("trace:invalid_request_identity")
            continue
        trace_rows.append(row)
    trace_by_id = {row["request_id"]: row for row in trace_rows}
    if len(trace_by_id) != len(trace_rows):
        reasons.append("trace:duplicate_request_identity")
    models = trace_meta.get("models")
    phase_rows = trace_meta.get("phases")
    if (
        not isinstance(models, dict)
        or not models
        or not isinstance(phase_rows, list)
        or any(
            not isinstance(value, dict)
            or not isinstance(value.get("revision"), str)
            or not value["revision"]
            for value in (models.values() if isinstance(models, dict) else [])
        )
    ):
        reasons.append("trace:request_metadata_mismatch")
    model_revisions = {
        name: value["revision"]
        for name, value in (models if isinstance(models, dict) else {}).items()
        if isinstance(value, dict)
        and isinstance(value.get("revision"), str)
        and value["revision"]
    }
    phases = {}
    for phase in phase_rows if isinstance(phase_rows, list) else []:
        if (
            not isinstance(phase, dict)
            or not isinstance(phase.get("id"), str)
            or not phase["id"]
        ):
            reasons.append("trace:request_metadata_mismatch")
            continue
        if (
            not _number(phase.get("start_s"))
            or not _number(phase.get("end_s"))
            or phase["end_s"] <= phase["start_s"]
        ):
            reasons.append("trace:request_metadata_mismatch")
        phases[phase["id"]] = phase
    for record in trace_rows:
        phase = phases.get(record.get("phase_id"), {})
        if (
            record.get("trace_id") != trace_meta.get("trace_id")
            or record.get("scenario_id") != trace_meta.get("scenario_id")
            or record.get("model_revision") != model_revisions.get(record.get("model"))
            or record.get("model") not in model_revisions
            or not all(_number(phase.get(field)) for field in ("start_s", "end_s"))
            or not _number(record.get("scheduled_offset_s"))
            or not (
                phase.get("start_s", 0)
                <= record.get("scheduled_offset_s", -1)
                < phase.get("end_s", 0)
            )
        ):
            reasons.append("trace:request_metadata_mismatch")
    first_meta, _ = _sidecar(python_paths[0])
    replay_settings = (
        first_meta.get("replay_settings") if isinstance(first_meta, dict) else None
    )
    time_scale = (
        replay_settings.get("time_scale", 1.0)
        if isinstance(replay_settings, dict)
        else 1.0
    )
    if (
        not isinstance(time_scale, (int, float))
        or isinstance(time_scale, bool)
        or not isfinite(time_scale)
        or time_scale <= 0
    ):
        reasons.append("runs:invalid_time_scale")
        time_scale = 1.0
    runs = [
        _read_run(path, implementation, trace_rows, time_scale)
        for implementation, paths in (("python", python_paths), ("rust", rust_paths))
        for path in paths
    ]
    active_end = trace_meta.get("active_observation_end_s")
    duration_end = trace_meta.get("duration_s")
    valid_active = (
        isinstance(active_end, (int, float))
        and not isinstance(active_end, bool)
        and isfinite(active_end)
    )
    valid_duration = (
        isinstance(duration_end, (int, float))
        and not isinstance(duration_end, bool)
        and isfinite(duration_end)
    )
    if (
        not valid_active
        or not valid_duration
        or active_end < 0
        or duration_end < active_end
    ):
        reasons.append("trace:observation_boundaries_missing_or_invalid")
        active_end = None
        duration_end = None
    elif active_end is not None:
        active_end /= time_scale
        duration_end /= time_scale
    by_side_pair = {side: {} for side in SIDES}
    for run in runs:
        meta = run["metadata"]
        pair = meta.get("pair_number")
        side = (
            meta.get("implementation")
            if meta.get("implementation") in SIDES
            else "unknown"
        )
        if side in SIDES and type(pair) is int and pair in (1, 2, 3):
            if pair in by_side_pair[side]:
                reasons.append(f"duplicate_{side}_pair_{pair}")
            by_side_pair[side][pair] = run
        if run["reasons"]:
            reasons.extend(
                f"{side or 'unknown'}_pair_{pair}:{reason}" for reason in run["reasons"]
            )
        if (
            meta.get("trace_sha256") != trace_hash
            or meta.get("trace_metadata_sha256") != metadata_hash
        ):
            reasons.append(f"{side}_pair_{pair}:trace_hash_mismatch")
        if meta.get("trace_id") != trace_meta.get("trace_id"):
            reasons.append(f"{side}_pair_{pair}:trace_id_mismatch")
        if meta.get("declared_model_revisions") != model_revisions:
            reasons.append(f"{side}_pair_{pair}:declared_model_revisions_mismatch")
        if meta.get("serving_config_model_revisions") != model_revisions:
            reasons.append(
                f"{side}_pair_{pair}:serving_config_model_revisions_mismatch"
            )
        if meta.get("full_observation_window") is not True:
            reasons.append(f"{side}_pair_{pair}:full_observation_window_missing")
        settings = meta.get("replay_settings")
        scale = settings.get("time_scale") if isinstance(settings, dict) else None
        if (
            not isinstance(settings, dict)
            or any(
                type(settings.get(key)) is not int or settings[key] <= 0
                for key in ("max_inflight", "max_connections")
            )
            or not _number(settings.get("drain_timeout_s"))
            or settings["drain_timeout_s"] <= 0
        ):
            reasons.append(f"{side}_pair_{pair}:replay_settings_missing_or_invalid")
        elapsed = meta.get("replay_elapsed_s")
        duration = trace_meta.get("duration_s")
        if (
            not _number(scale)
            or scale == 0
            or not _number(elapsed)
            or not _number(duration)
            or not isinstance(settings, dict)
            or settings.get("duration_s") != duration
            or (
                meta.get("full_observation_window") is True
                and elapsed < duration / scale
            )
        ):
            reasons.append(
                f"{side}_pair_{pair}:observation_window_metadata_inconsistent"
            )
        if not meta.get("server_runtime_manifest"):
            reasons.append(f"{side}_pair_{pair}:server_runtime_manifest_missing")
        manifest = meta.get("server_runtime_manifest")
        if not isinstance(manifest, dict):
            manifest = {}
        gateway_runtime = manifest.get("gateway", {})
        if not isinstance(gateway_runtime, dict):
            gateway_runtime = {}
        if not _runtime_versions_valid(manifest, side):
            reasons.append(f"{side}_pair_{pair}:runtime_versions_incomplete")
        hardware = manifest.get("hardware")
        if not isinstance(hardware, dict) or hardware.get("kind") not in (
            "two-t4",
            "cpu-fixture",
        ):
            reasons.append(
                f"{side}_pair_{pair}:hardware_observation_missing_or_unsupported"
            )
        elif hardware.get("kind") == "two-t4":
            devices = hardware.get("devices")
            if (
                not isinstance(devices, list)
                or len(devices) != 2
                or any(
                    not isinstance(row, dict)
                    or row.get("name") != "Tesla T4"
                    or not isinstance(row.get("uuid"), str)
                    for row in devices
                )
                or len(
                    {
                        row["uuid"]
                        for row in devices
                        if isinstance(row, dict) and isinstance(row.get("uuid"), str)
                    }
                )
                != 2
            ):
                reasons.append(
                    f"{side}_pair_{pair}:two_t4_hardware_observation_invalid"
                )
            sources = meta.get("worker_identity_sources")
            declared = (
                sources.get("declared_from_serving_config", {})
                if isinstance(sources, dict)
                else {}
            )
            configured_uuids = (
                {
                    row.get("gpu_uuid")
                    for row in declared.values()
                    if isinstance(row, dict) and isinstance(row.get("gpu_uuid"), str)
                }
                if isinstance(declared, dict)
                else set()
            )
            observed_uuids = (
                {
                    row.get("uuid")
                    for row in devices
                    if isinstance(row, dict) and isinstance(row.get("uuid"), str)
                }
                if isinstance(devices, list)
                else set()
            )
            if configured_uuids != observed_uuids:
                reasons.append(
                    f"{side}_pair_{pair}:configured_and_observed_gpu_identity_mismatch"
                )
        if not _hex_digest(meta.get("server_runtime_manifest_sha256")):
            reasons.append(f"{side}_pair_{pair}:runtime_manifest_hash_missing")
        rust_runtime = gateway_runtime.get("rust")
        if side == "rust" and (
            not isinstance(rust_runtime, dict)
            or rust_runtime.get("release_binary_sha256")
            != meta.get("rust_release_binary_sha256")
        ):
            reasons.append(f"{side}_pair_{pair}:runtime_binary_hash_mismatch")
    if any(set(by_side_pair[side]) != {1, 2, 3} for side in SIDES):
        reasons.append("missing_or_invalid_pair_numbers")
    order_keys = (
        ("python", 1),
        ("rust", 1),
        ("rust", 2),
        ("python", 2),
        ("python", 3),
        ("rust", 3),
    )
    try:
        times = [
            datetime.fromisoformat(by_side_pair[side][number]["metadata"]["started_at"])
            for side, number in order_keys
        ]
        if any(right <= left for left, right in zip(times, times[1:])):
            reasons.append("runs:alternating_pair_order_mismatch")
    except (KeyError, ValueError, TypeError):
        reasons.append("runs:run_start_timestamps_missing")
    # All six runs must describe one build, config, trace, worker runtime, and replay setup.
    for field in (
        "source_commit",
        "trace_sha256",
        "trace_metadata_sha256",
        "serving_config_sha256",
        "declared_model_revisions",
        "serving_config_model_revisions",
        "replay_settings",
    ):
        observed = {
            json.dumps(run["metadata"].get(field), sort_keys=True) for run in runs
        }
        if len(observed) != 1:
            reasons.append(f"runs:{field}_mismatch")
    worker_runtime_set = {
        json.dumps(_runtime_manifest(run["metadata"]).get("worker"), sort_keys=True)
        for run in runs
    }
    if len(worker_runtime_set) != 1:
        reasons.append("runs:worker_runtime_version_mismatch")
    hardware_observations = {
        json.dumps(_runtime_manifest(run["metadata"]).get("hardware"), sort_keys=True)
        for run in runs
    }
    if len(hardware_observations) != 1 or "null" in hardware_observations:
        reasons.append("runs:hardware_observation_mismatch_or_missing")
    client_runtime_set = {
        json.dumps(run["metadata"].get("observed_runtime"), sort_keys=True)
        for run in runs
    }
    if len(client_runtime_set) != 1:
        reasons.append("runs:replay_client_runtime_version_mismatch")
    for side in SIDES:
        gateway_runtime_set = {
            json.dumps(_gateway_runtime(run["metadata"]).get(side), sort_keys=True)
            for run in runs
            if run["metadata"].get("implementation") == side
        }
        if len(gateway_runtime_set) != 1:
            reasons.append(f"runs:{side}_gateway_runtime_version_mismatch")
        binary_hashes = [
            run["metadata"].get("rust_release_binary_sha256")
            for run in runs
            if run["metadata"].get("implementation") == side
        ]
        if side == "rust" and (
            not binary_hashes
            or not all(_hex_digest(value) for value in binary_hashes)
            or len(set(binary_hashes)) != 1
        ):
            reasons.append("runs:rust_release_binary_mismatch")
        manifest_hashes = [
            run["metadata"].get("server_runtime_manifest_sha256")
            for run in runs
            if run["metadata"].get("implementation") == side
        ]
        if (
            not manifest_hashes
            or not all(_hex_digest(value) for value in manifest_hashes)
            or len(set(manifest_hashes)) != 1
        ):
            reasons.append(f"runs:{side}_runtime_manifest_mismatch")
    pair_reports = []
    for number in (1, 2, 3):
        pair_runs = {side: by_side_pair[side].get(number) for side in SIDES}
        complete_runs = {
            side: bool(
                run
                and not run["reasons"]
                and run["missing_count"] == 0
                and run["metadata"].get("complete") is True
                and run["metadata"].get("full_observation_window") is True
                and _number(run["metadata"].get("replay_elapsed_s"))
                and duration_end is not None
                and run["metadata"]["replay_elapsed_s"] >= duration_end
            )
            for side, run in pair_runs.items()
        }
        py_meta = pair_runs["python"]["metadata"] if pair_runs["python"] else {}
        rs_meta = pair_runs["rust"]["metadata"] if pair_runs["rust"] else {}
        for key in (
            "trace_id",
            "trace_sha256",
            "trace_metadata_sha256",
            "serving_config_sha256",
            "declared_model_revisions",
            "replay_settings",
            "source_commit",
        ):
            if py_meta.get(key) != rs_meta.get(key):
                reasons.append(f"pair_{number}:{key}_mismatch")
        if py_meta.get("serving_config_sha256") is None:
            reasons.append(f"pair_{number}:missing_config_hash")
        if rs_meta.get("rust_release_binary_sha256") is None:
            reasons.append(f"pair_{number}:missing_rust_release_binary_hash")
        py_runtime = _runtime_manifest(py_meta).get("worker")
        rs_runtime = _runtime_manifest(rs_meta).get("worker")
        if py_runtime != rs_runtime:
            reasons.append(f"pair_{number}:worker_runtime_version_mismatch")
        py_sources = py_meta.get("worker_identity_sources")
        rs_sources = rs_meta.get("worker_identity_sources")
        py_workers = (
            py_sources.get("reported_by_gateway_metrics", {})
            if isinstance(py_sources, dict)
            else {}
        )
        rs_workers = (
            rs_sources.get("reported_by_gateway_metrics", {})
            if isinstance(rs_sources, dict)
            else {}
        )
        if not isinstance(py_workers, dict):
            py_workers = {}
        if not isinstance(rs_workers, dict):
            rs_workers = {}
        for side, workers in (("python", py_workers), ("rust", rs_workers)):
            if not workers:
                reasons.append(f"pair_{number}:{side}_worker_identity_unavailable")

        def hardware_identity(workers):
            return {
                worker_id: (
                    row.get("host"),
                    row.get("physical_gpu_uuid") or row.get("gpu_uuid"),
                    row.get("cuda_device"),
                )
                for worker_id, row in workers.items()
                if isinstance(row, dict)
            }

        if (
            py_workers
            and rs_workers
            and hardware_identity(py_workers) != hardware_identity(rs_workers)
        ):
            reasons.append(f"pair_{number}:reported_worker_hardware_identity_mismatch")
        python_rows = pair_runs["python"]["rows"] if pair_runs["python"] else {}
        rust_rows = pair_runs["rust"]["rows"] if pair_runs["rust"] else {}
        groups = []
        dimensions = [("all", "all", "all")]
        for record in trace_rows:
            dimensions.extend(
                [
                    (record["phase_id"], record["model"], kind)
                    for kind in ("combined", "json", "sse")
                ]
            )
        unique = sorted(set(dimensions))
        for phase, model, traffic_kind in unique:
            selected = [
                record
                for record in trace_rows
                if (phase == "all" or record["phase_id"] == phase)
                and (model == "all" or record["model"] == model)
                and (
                    traffic_kind in ("all", "combined")
                    or record["stream"] == (traffic_kind == "sse")
                )
            ]
            members = {
                side: [
                    {
                        "request_id": row["request_id"],
                        "row": (python_rows if side == "python" else rust_rows).get(
                            row["request_id"]
                        ),
                    }
                    for row in selected
                ]
                for side in SIDES
            }
            phase_data = phases.get(phase)
            phase_duration = (
                max(
                    0,
                    min(phase_data["end_s"] / time_scale, active_end)
                    - phase_data["start_s"] / time_scale,
                )
                if phase_data
                and all(
                    _number(phase_data.get(field)) for field in ("start_s", "end_s")
                )
                and active_end is not None
                else active_end
                if phase == "all"
                else 0
            )
            phase_end = (
                min(phase_data["end_s"] / time_scale, active_end)
                if phase_data
                and all(
                    _number(phase_data.get(field)) for field in ("start_s", "end_s")
                )
                and active_end is not None
                else active_end
            )
            summaries = {
                side: _summary(
                    members[side],
                    trace_by_id,
                    active_end,
                    duration_end,
                    time_scale,
                    phase_duration,
                    complete_runs[side],
                    phase_end,
                )
                for side in SIDES
            }
            groups.append(
                {
                    "phase_id": phase,
                    "model": model,
                    "traffic": traffic_kind,
                    **summaries,
                    "rust_minus_python": _delta(summaries["rust"], summaries["python"]),
                }
            )
        pair_reports.append(
            {
                "pair_number": number,
                "python": pair_runs["python"],
                "rust": pair_runs["rust"],
                "groups": groups,
            }
        )
    eligibility_reasons = sorted(set(reasons))
    return {
        "schema_version": 1,
        "kind": "gateway_three_pair_comparison",
        "comparison_eligible": not eligibility_reasons,
        "eligibility_reasons": eligibility_reasons,
        "winner": None,
        "trace": {
            "path": str(trace_path),
            "trace_id": trace_meta.get("trace_id"),
            "sha256": trace_hash,
            "metadata_sha256": metadata_hash,
            "request_count": len(raw_trace_rows),
            "duration_s": trace_meta.get("duration_s"),
            "active_observation_end_s": trace_meta.get("active_observation_end_s"),
            "replay_time_scale": time_scale,
            "scaled_duration_s": duration_end,
            "scaled_active_observation_end_s": active_end,
            "phases": trace_meta.get("phases", []),
        },
        "pair_order": ["python_then_rust", "rust_then_python", "python_then_rust"],
        "run_files": {
            side: [str(path) for path in paths]
            for side, paths in (("python", python_paths), ("rust", rust_paths))
        },
        "configured_gateway_service_timeout_seconds": {"python": 180, "rust": 120},
        "worker_hardware_identity_note": "Worker identity is reported by serving configuration and gateway metrics; the replay client does not independently attest hardware.",
        "operator_supplied_hardware_observation": _runtime_manifest(
            runs[0]["metadata"]
        ).get("hardware")
        if runs
        else None,
        "hardware_observation_note": "The replay client checks the operator-supplied two-T4 UUID list against configured UUIDs; it does not query nvidia-smi itself.",
        "metric_definitions": {
            "completion_latency_ms": "client request submission to normally framed, validated HTTP EOF",
            "offered_latency_ms": "scheduled arrival to normally framed, validated HTTP EOF",
            "streamed_first_text_latency_ms": "client request submission to first nonempty SSE content",
            "goodput": "valid successes completed within 10 seconds of scheduled arrival and before active observation boundary",
            "output_tokens_per_second_per_request": "validated completion tokens divided by submission-to-EOF seconds",
        },
        "pairs": pair_reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument(
        "--python", nargs=3, required=True, metavar=("PAIR1", "PAIR2", "PAIR3")
    )
    parser.add_argument(
        "--rust", nargs=3, required=True, metavar=("PAIR1", "PAIR2", "PAIR3")
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = compare_gateway_pairs(args.trace, args.python, args.rust)
    # Comparison artifacts contain environment and observed worker metadata.
    output = Path(args.output)
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(encoded)
    print(
        json.dumps(
            {
                "output": str(output),
                "comparison_eligible": report["comparison_eligible"],
                "reasons": report["eligibility_reasons"],
            }
        )
    )
    return 0 if report["comparison_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
