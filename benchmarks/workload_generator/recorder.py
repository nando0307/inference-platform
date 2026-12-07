"""Raw result persistence and load-generator accuracy summaries."""

import json
import os
from pathlib import Path


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, round(fraction * (len(values) - 1)))
    return values[index]


def summarize_results(results, intended_count=None):
    scheduled = intended_count if intended_count is not None else len(results)
    submitted = sum(row.get("actual_submit_offset_s") is not None for row in results)
    not_submitted = sum(row.get("status") == "not_submitted" for row in results)
    delays = [
        row["scheduling_delay_ms"]
        for row in results
        if row.get("scheduling_delay_ms") is not None
    ]
    submitted_ratio = submitted / scheduled if scheduled else 1.0
    return {
        "scheduled_requests": scheduled,
        "submitted_requests": submitted,
        "not_submitted_requests": not_submitted,
        "submission_ratio": submitted_ratio,
        "scheduling_delay_ms": {
            "count": len(delays),
            "p50": percentile(delays, 0.50),
            "p95": percentile(delays, 0.95),
            "p99": percentile(delays, 0.99),
        },
        "limited_by_client": not_submitted > 0 or submitted_ratio < 0.99,
    }


def write_results(results, path: str | Path, *, intended_count=None, run_metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(results, intended_count=intended_count)
    if run_metadata is not None and run_metadata.get("complete") is not True:
        summary.update(
            status="incomplete", incomplete_reason=run_metadata.get("incomplete_reason")
        )
    outputs = [
        (path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in results)),
        (
            path.with_suffix(".summary.json"),
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
        ),
    ]
    if run_metadata is not None:
        outputs.append(
            (
                path.with_suffix(".run.json"),
                json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
            )
        )
    reserved = []
    complete = False
    try:
        for target, _ in outputs:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            reserved.append((target, fd))
            os.fchmod(fd, 0o600)
        for (_, content), (_, fd) in zip(outputs, reserved):
            data = memoryview(content.encode("utf-8"))
            while data:
                data = data[os.write(fd, data) :]
        complete = True
    finally:
        for _, fd in reserved:
            os.close(fd)
        if not complete:
            for target, _ in reserved:
                target.unlink()
