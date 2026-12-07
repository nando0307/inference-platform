"""Bounded, open-loop capacity measurements against an already-running server.

This command sends real generation requests. It never starts a server or allocates
hardware; use it only with an explicitly selected, already-running placement.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
import platform
import signal
import subprocess
import tempfile
from time import perf_counter
from pathlib import Path

import httpx

from benchmarks.common import distribution
from benchmarks.workload_generator.executor import (
    _strict_json, _validate_json_completion,
)
from src.serving_config import validate_config

SCHEMA_VERSION = 2
MAX_REQUESTS_PER_STEP = 100_000
MAX_STEP_SECONDS = 600
MAX_REQUEST_TIMEOUT_SECONDS = 120
MAX_RUN_SECONDS = 3600
MAX_INFLIGHT = 128


def _bounded_inflight(value):
    if type(value) is not int or not 1 <= value <= MAX_INFLIGHT:
        raise ValueError(f"max_inflight must be an integer from 1 to {MAX_INFLIGHT}")
    return value


def _positive_integer(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if value <= 0:
        raise ValueError(f"{label} must be positive")


def validate_rates(rates, duration_s):
    if not rates or len(set(rates)) != len(rates):
        raise ValueError("Provide one or more unique offered rates")
    for rate in rates:
        _positive(rate, "rate")
    _positive(duration_s, "duration_s")
    if duration_s > MAX_STEP_SECONDS:
        raise ValueError(f"duration_s must not exceed {MAX_STEP_SECONDS} seconds")
    count = 0
    for rate in rates:
        scheduled = rate * duration_s
        if not math.isfinite(scheduled):
            raise ValueError("rate times duration_s must be finite")
        count += math.ceil(scheduled)
    if count > MAX_REQUESTS_PER_STEP:
        raise ValueError(f"Calibration would schedule {count} requests; limit is {MAX_REQUESTS_PER_STEP}")
    return count


def validate_request_budget(rates, duration_s, warmups):
    scheduled = validate_rates(rates, duration_s)
    if type(warmups) is not int or warmups < 1:
        raise ValueError("warmups must be an integer of at least one")
    total = scheduled + warmups
    if total > MAX_REQUESTS_PER_STEP:
        raise ValueError(f"Calibration would send {total} requests including warmups; limit is {MAX_REQUESTS_PER_STEP}")
    return total


def _calibration_distribution(values):
    values = sorted(value for value in values if value is not None)
    summary = distribution(values)
    if not values:
        summary["p99"] = None
        return summary
    position = (len(values) - 1) * 0.99
    lower, upper = math.floor(position), math.ceil(position)
    summary["p99"] = values[lower] + (values[upper] - values[lower]) * (position - lower)
    return summary


def _response_summary(rows, elapsed_s, slo_ms):
    successes = [r for r in rows if r["status"] == "success"]
    latencies = [r["e2e_ms"] for r in successes]
    good = [r for r in successes
            if r["completion_offset_s"] < elapsed_s
            and r["scheduled_to_completion_ms"] <= slo_ms]
    count = len(rows)
    completed_in_window = [r for r in successes if r["completion_offset_s"] < elapsed_s]
    drained = [r for r in successes if r["completion_offset_s"] >= elapsed_s]
    output_tokens_in_window = sum(r["completion_tokens"] for r in completed_in_window)
    output_tokens_in_drain = sum(r["completion_tokens"] for r in drained)
    return {
        "scheduled": count,
        "offered": sum(r["offered"] for r in rows),
        "submitted": sum(r["submitted"] for r in rows),
        "generator_dropped": sum(r["status"] == "generator_dropped" for r in rows),
        "incomplete": sum(r["status"] == "incomplete" for r in rows),
        "completed": len(successes),
        "completed_during_window": len(completed_in_window),
        "completed_during_drain": len(drained),
        "completion_tokens_during_window": output_tokens_in_window,
        "completion_tokens_during_drain": output_tokens_in_drain,
        "slo_goodput_rps": len(good) / elapsed_s if elapsed_s else 0.0,
        "goodput_fraction": len(good) / count if count else 0.0,
        "rejected": sum(r["status"] == "rejected" for r in rows),
        "failed": sum(r["status"] == "error" for r in rows),
        "timed_out": sum(r.get("error_code") == "timeout" for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in successes),
        "completion_tokens": sum(r["completion_tokens"] for r in successes),
        "successful_output_tokens_per_second": (
            output_tokens_in_window / elapsed_s if completed_in_window and elapsed_s else None),
        "latency_ms": _calibration_distribution(latencies),
        "queue_wait_ms": _calibration_distribution([r["queue_wait_ms"] for r in rows if r["submitted"]]),
        "scheduling_delay_ms": _calibration_distribution([r["scheduling_delay_ms"] for r in rows if r["offered"]]),
        "offered_to_completion_ms": _calibration_distribution([
            r["offered_to_completion_ms"] for r in successes]),
        "scheduled_to_completion_ms": _calibration_distribution([
            r["scheduled_to_completion_ms"] for r in successes]),
        "slo_ms": slo_ms,
        "measurement_seconds": elapsed_s,
    }


async def _validated_completion(client, url, payload, *, model, max_tokens, timeout_s):
    record = {"model": model, "max_tokens": max_tokens}
    async with asyncio.timeout(timeout_s):
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code != 200:
                return ("rejected" if response.status_code == 429 else "http_error",
                        None, response.status_code, None, None)
            if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
                raise ValueError("invalid_json_content_type")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > 1_048_576:
                    raise ValueError("oversized_response")
                body.extend(chunk)
            # Leaving the stream context after iterator EOF confirms complete HTTP framing.
            completion = _strict_json(bytes(body))
            usage = _validate_json_completion(completion, record, response)
            finish = completion["choices"][0]["finish_reason"]
            return "success", usage, response.status_code, completion["id"], finish


async def _snapshot(client, base_url):
    result = {}
    for name, path in (("health", "/health"), ("ready", "/ready"), ("metrics", "/metrics")):
        try:
            response = await client.get(base_url.rstrip("/") + path)
            result[name] = {"http_status": response.status_code}
            if response.status_code == 200:
                try:
                    result[name]["body"] = response.json()
                except ValueError:
                    result[name]["body"] = None
        except httpx.HTTPError as error:
            result[name] = {"error": type(error).__name__}
    return result


def _check_placement(snapshot, config):
    if snapshot.get("health", {}).get("http_status") != 200:
        raise ValueError("Serving endpoint health preflight failed")
    if snapshot.get("ready", {}).get("http_status") != 200:
        raise ValueError("Serving endpoint is not ready")
    metrics = snapshot.get("metrics", {})
    body = metrics.get("body")
    if metrics.get("http_status") != 200 or not isinstance(body, dict):
        raise ValueError("Serving endpoint placement metrics unavailable")
    workers = body.get("workers")
    expected = {w.id: (w.model, next(m.revision for m in config.models.values() if m.id == w.model),
                       w.gpu_uuid) for w in config.workers}
    if (body.get("placement") != config.placement
            or not isinstance(body.get("active_worker_ids"), list)
            or set(body["active_worker_ids"]) != set(expected)
            or not isinstance(workers, dict) or not set(expected) <= set(workers)
            or not isinstance(body.get("models"), dict)
            or set(body["models"]) != {m.id for m in config.models.values()}):
        raise ValueError("Serving endpoint placement does not match configuration")
    for worker_id, (model, revision, gpu_uuid) in expected.items():
        row = workers[worker_id]
        if (not isinstance(row, dict) or (row.get("model"), row.get("revision"),
                row.get("physical_gpu_uuid"), row.get("state"))
                != (model, revision, gpu_uuid, "ready")):
            raise ValueError("Serving endpoint placement does not match configuration")
    for model_id, model_row in body["models"].items():
        expected_ready = sum(item[0] == model_id for item in expected.values())
        if not isinstance(model_row, dict) or model_row.get("ready") != expected_ready:
            raise ValueError("Serving endpoint placement does not match configuration")


async def _warmup(client, base_url, model, messages, max_tokens, count, timeout_s, temperature, top_p,
                  samples, checkpoint=None):
    for iteration in range(1, count + 1):
        started = perf_counter()
        try:
            status, usage, http_status, request_id, finish = await _validated_completion(
                client, base_url.rstrip("/") + "/v1/chat/completions", {
                    "model": model, "messages": messages, "max_tokens": max_tokens,
                    "temperature": temperature, "top_p": top_p, "stream": False,
                }, model=model, max_tokens=max_tokens, timeout_s=timeout_s)
            if status != "success":
                raise ValueError(f"http_{http_status}")
        except (httpx.HTTPError, ValueError, TimeoutError) as error:
            raise ValueError(f"Warmup request {iteration} failed validation or transport") from error
        sample = {"iteration": iteration, "e2e_ms": (perf_counter() - started) * 1000,
                  "status": "success", "http_status": http_status,
                  "prompt_tokens": usage["prompt_tokens"],
                  "completion_tokens": usage["completion_tokens"], "response_id": request_id,
                  "finish_reason": finish}
        samples.append(sample)
        if checkpoint is not None:
            checkpoint()
    return samples


async def _step(client, base_url, model, messages, max_tokens, rate, duration_s,
                *, max_inflight, max_pending, timeout_s, slo_ms, temperature, top_p, step=None,
                checkpoint=None):
    _bounded_inflight(max_inflight)
    _positive_integer(max_tokens, "max_tokens")
    capacity = _positive_integer(max_pending, "max_pending")
    count = validate_rates([rate], duration_s)
    step = {} if step is None else step
    queue = asyncio.Queue(maxsize=capacity)
    rows = []
    epoch = perf_counter()

    async def worker():
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                return
            row = item
            now = perf_counter()
            row["submitted"] = True
            row["submit_offset_s"] = now - epoch
            row["queue_wait_ms"] = max(0, (now - epoch - row["offered_at"]) * 1000)
            payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
                       "temperature": temperature, "top_p": top_p, "stream": False}
            try:
                status, usage, http_status, request_id, finish = await _validated_completion(
                    client, base_url.rstrip("/") + "/v1/chat/completions", payload,
                    model=model, max_tokens=max_tokens, timeout_s=timeout_s)
                row["http_status"] = http_status
                if status == "success":
                    row.update(status="success", prompt_tokens=usage["prompt_tokens"],
                               completion_tokens=usage["completion_tokens"], response_id=request_id,
                               total_tokens=usage["total_tokens"], finish_reason=finish)
                else:
                    row.update(status="rejected" if status == "rejected" else "error",
                               error_code=f"http_{http_status}")
            except httpx.TimeoutException:
                row.update(status="error", error_code="timeout")
            except TimeoutError:
                row.update(status="error", error_code="timeout")
            except asyncio.CancelledError:
                row.update(status="incomplete", error_code="cancelled")
                raise
            except httpx.HTTPError:
                row.update(status="error", error_code="transport_error")
            except ValueError as error:
                row.update(status="error", error_code=str(error)[:80] or "invalid_response")
            finally:
                row["completion_offset_s"] = perf_counter() - epoch
                row["e2e_ms"] = (row["completion_offset_s"] - row["submit_offset_s"]) * 1000
                row["offered_to_completion_ms"] = (
                    (row["completion_offset_s"] - row["offered_at"]) * 1000
                    if row["status"] == "success" else None)
                row["scheduled_to_completion_ms"] = (
                    (row["completion_offset_s"] - row["scheduled_offset_s"]) * 1000
                    if row["status"] == "success" else None)
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(min(max_inflight, count))]
    finished = False
    try:
        for index in range(count):
            due = index / rate
            delay = epoch + due - perf_counter()
            await asyncio.sleep(max(0, delay))
            row = {"iteration": index + 1, "scheduled_offset_s": due,
                   "offered_at": perf_counter() - epoch, "submit_offset_s": None,
                   "completion_offset_s": None, "offered_to_completion_ms": None,
                   "scheduled_to_completion_ms": None,
                   "queue_wait_ms": None, "e2e_ms": None,
                   "http_status": None, "status": "generator_dropped", "error_code": None,
                   "submitted": False, "offered": False,
                   "scheduling_delay_ms": None, "prompt_tokens": None, "completion_tokens": None}
            row["model"] = model
            if row["offered_at"] < duration_s:
                row["offered"] = True
                row["scheduling_delay_ms"] = max(0, (row["offered_at"] - due) * 1000)
                try:
                    queue.put_nowait(row)
                    row["status"] = "pending"
                except asyncio.QueueFull:
                    pass
            rows.append(row)
        remaining = epoch + duration_s - perf_counter()
        if remaining > 0:
            await asyncio.sleep(remaining)
        await queue.join()
        for _ in workers:
            await queue.put(None)
        await asyncio.gather(*workers)
        finished = True
    finally:
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        for row in rows:
            if row["status"] == "pending":
                row.update(status="incomplete", error_code="cancelled_before_submission")
        rows.sort(key=lambda row: row["iteration"])
        elapsed = perf_counter() - epoch
        step.update(offered_rate_rps=rate, rows=rows,
                    summary=_response_summary(rows, duration_s if finished else min(elapsed, duration_s), slo_ms),
                    actual_elapsed_seconds=elapsed, complete=finished)
        if checkpoint is not None:
            checkpoint()
    return step


def _revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


async def run_calibration(*, url, config_path, model, rates, duration_s, max_tokens,
                          max_inflight, max_pending, timeout_s, slo_ms, messages, warmups=3,
                          temperature=0, top_p=1, run_timeout_s=None, checkpoint=None):
    run_timeout_s = MAX_RUN_SECONDS if run_timeout_s is None else run_timeout_s
    _positive(run_timeout_s, "run_timeout_s")
    if run_timeout_s > MAX_RUN_SECONDS:
        raise ValueError("run_timeout_s exceeds the one-hour limit")
    config_bytes = Path(config_path).read_bytes()
    config_text = config_bytes.decode("utf-8", errors="strict")
    config = validate_config(_strict_json(config_text))
    model_spec = next((m for m in config.models.values() if m.id == model), None)
    if model_spec is None:
        raise ValueError("Selected model is not declared by the serving configuration")
    if not any(w.model == model for w in config.workers):
        raise ValueError("Selected model has no worker in the serving configuration")
    validate_request_budget(rates, duration_s, warmups)
    for name, value in (("timeout_s", timeout_s), ("slo_ms", slo_ms)):
        _positive(value, name)
    _positive_integer(max_tokens, "max_tokens")
    _positive_integer(max_pending, "max_pending")
    _bounded_inflight(max_inflight)
    if timeout_s > MAX_REQUEST_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_s must not exceed {MAX_REQUEST_TIMEOUT_SECONDS} seconds")
    if max_tokens > model_spec.context_tokens:
        raise ValueError("max_tokens exceeds the configured model context limit")
    target = httpx.URL(url)
    if (target.scheme not in ("http", "https") or not target.host or target.query or target.fragment
            or target.username or target.password):
        raise ValueError("URL must be an HTTP(S) base URL without credentials, query or fragment")
    if target.scheme == "http":
        host = target.host.lower().rstrip(".")
        try:
            loopback = ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if not loopback:
            raise ValueError("Remote serving URLs must use HTTPS; HTTP is allowed only for loopback hosts")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(m, dict) or set(m) != {"role", "content"}
        or m["role"] not in {"user", "system", "assistant"}
        or not isinstance(m["content"], str) or not m["content"].strip() for m in messages
    ):
        raise ValueError("messages must be nonempty chat messages")
    prompt_text = "\n".join(message["content"] for message in messages)
    result = {
        "schema_version": SCHEMA_VERSION, "kind": "vllm_capacity_calibration",
        "created_at": datetime.now(timezone.utc).isoformat(), "git_revision": _revision(),
        "environment": {"platform": platform.platform(), "architecture": platform.machine(),
                        "python": platform.python_version()},
        "target": {"url": str(target).rstrip("/"), "placement": config.placement,
                   "config_path": str(config_path),
                   "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                   "model": model, "model_revision": model_spec.revision,
                   "worker_ids": sorted(w.id for w in config.workers if w.model == model),
                   "bearer_auth_configured": bool(os.environ.get("INFERENCE_API_TOKEN", "").strip())},
        "workload": {"message_count": len(messages),
                     "content_codepoints": sum(len(message["content"]) for message in messages),
                     "content_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
                     "max_tokens": max_tokens,
                     "temperature": temperature, "top_p": top_p,
                     "duration_seconds_per_rate": duration_s, "rates_rps": rates,
                     "max_inflight": max_inflight, "max_pending": max_pending,
                     "request_timeout_seconds": timeout_s, "slo_ms": slo_ms,
                     "arrival_process": "constant_open_loop"},
        "warmups": [], "preflight": {}, "postflight": {}, "steps": [],
        "complete": False, "calibration_passed": False, "incomplete_reason": None,
    }
    def save_checkpoint():
        if checkpoint is not None:
            checkpoint(result)

    save_checkpoint()
    limits = httpx.Limits(max_connections=max_inflight, max_keepalive_connections=max_inflight)
    token = os.environ.get("INFERENCE_API_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    try:
        async with asyncio.timeout(run_timeout_s):
            async with httpx.AsyncClient(timeout=None, limits=limits, headers=headers,
                                         trust_env=False, follow_redirects=False) as client:
                result["preflight"] = await _snapshot(client, str(target))
                _check_placement(result["preflight"], config)
                await _warmup(client, str(target), model, messages, max_tokens,
                              warmups, timeout_s, temperature, top_p, result["warmups"],
                              checkpoint=save_checkpoint)
                for rate in rates:
                    before = await _snapshot(client, str(target))
                    _check_placement(before, config)
                    step = {"snapshot_before": before}
                    result["steps"].append(step)
                    await _step(client, str(target), model, messages, max_tokens, rate, duration_s,
                                max_inflight=max_inflight, max_pending=max_pending,
                                timeout_s=timeout_s, slo_ms=slo_ms,
                                temperature=temperature, top_p=top_p, step=step,
                                checkpoint=save_checkpoint)
                    step["snapshot_after"] = await _snapshot(client, str(target))
                    _check_placement(step["snapshot_after"], config)
                result["postflight"] = await _snapshot(client, str(target))
                _check_placement(result["postflight"], config)
        result["complete"] = all(step.get("complete") is True for step in result["steps"])
        result["incomplete_reason"] = None if result["complete"] else "step_incomplete"
        result["client_limited"] = any(
            step.get("summary", {}).get("generator_dropped", 0) > 0 for step in result["steps"])
        result["calibration_passed"] = (
            result["complete"] and len(result["warmups"]) == warmups
            and all(sample.get("status") == "success" for sample in result["warmups"])
            and all(step.get("complete") is True
                    and step.get("summary", {}).get("completed") == step.get("summary", {}).get("scheduled")
                    and step.get("summary", {}).get("failed") == 0
                    and step.get("summary", {}).get("rejected") == 0
                    and step.get("summary", {}).get("generator_dropped") == 0
                    and step.get("summary", {}).get("incomplete") == 0
                    for step in result["steps"]))
        save_checkpoint()
    except TimeoutError:
        result.update(complete=False, incomplete_reason="deadline_exceeded")
        save_checkpoint()
    except asyncio.CancelledError:
        result.update(complete=False, incomplete_reason="interrupted")
        save_checkpoint()
    except (ValueError, httpx.HTTPError) as error:
        result.update(complete=False, incomplete_reason="validation_or_transport_failure")
        save_checkpoint()
        error.calibration_result = result
        raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Base URL for the running OpenAI-compatible server")
    parser.add_argument("--config", required=True, help="Serving configuration for the selected placement")
    parser.add_argument("--model", required=True, help="Model ID declared in --config")
    parser.add_argument("--output", required=True, help="New JSON evidence file; existing files are never replaced")
    parser.add_argument("--rate", type=float, action="append", required=True, dest="rates", help="Offered requests/s; repeat for each ascending step")
    parser.add_argument("--duration", type=float, default=30, help="Measurement seconds per rate")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-inflight", type=int, default=4)
    parser.add_argument("--max-pending", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--run-timeout", type=float, default=MAX_RUN_SECONDS, help="Total seconds including warmups and draining, at most 3600")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--slo-ms", type=float, default=10_000)
    parser.add_argument("--prompt", default="Reply with the word ready.")
    args = parser.parse_args(argv)
    if any(left >= right for left, right in zip(args.rates, args.rates[1:])):
        parser.error("Rate steps must be strictly ascending")
    output = Path(args.output)
    partial = Path(str(output) + ".partial.json")
    if output.exists() or partial.exists():
        parser.error("Output or partial evidence already exists; choose a new evidence file")

    def atomic_write(path, value, *, replace_reserved=False):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".calibration-", dir=path.parent)
        temporary = Path(temporary_name)
        try:
            os.fchmod(descriptor, 0o600)
            encoded = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            if replace_reserved:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
                temporary.unlink()
        finally:
            temporary.unlink(missing_ok=True)

    # Reserve both destinations before readiness checks, warmups, or generation traffic.
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    reserved_paths = []
    try:
        for reserved in (output, partial):
            descriptor = os.open(reserved, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(descriptor)
            reserved_paths.append(reserved)
    except FileExistsError:
        for reserved in reserved_paths:
            reserved.unlink(missing_ok=True)
        parser.error("Output or partial evidence already exists; choose a new evidence file")

    def checkpoint(value):
        atomic_write(partial, value, replace_reserved=True)

    try:
        async def run_with_signals():
            task = asyncio.create_task(run_calibration(
            url=args.url, config_path=args.config, model=args.model, rates=args.rates,
            duration_s=args.duration, max_tokens=args.max_tokens,
            max_inflight=args.max_inflight, max_pending=args.max_pending,
            timeout_s=args.timeout, slo_ms=args.slo_ms,
            messages=[{"role": "user", "content": args.prompt}],
            warmups=args.warmups, run_timeout_s=args.run_timeout, checkpoint=checkpoint,
            ))
            loop = asyncio.get_running_loop()
            installed = []
            for signum in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(signum, task.cancel)
                    installed.append(signum)
                except (NotImplementedError, RuntimeError):
                    pass
            try:
                return await task
            finally:
                for signum in installed:
                    loop.remove_signal_handler(signum)

        result = asyncio.run(run_with_signals())
        checkpoint(result)
        if result["complete"]:
            atomic_write(output, result, replace_reserved=True)
            partial.unlink(missing_ok=True)
        else:
            output.unlink(missing_ok=True)
    except (OSError, ValueError, httpx.HTTPError, TimeoutError) as error:
        partial_result = getattr(error, "calibration_result", None)
        if partial_result is not None:
            checkpoint(partial_result)
        else:
            partial.unlink(missing_ok=True)
        if output.exists() and output.stat().st_size == 0:
            output.unlink(missing_ok=True)
        parser.error(str(error))
    for step in result["steps"]:
        summary = step["summary"]
        latency = summary["latency_ms"]
        print(f"{step['offered_rate_rps']:g} rps: offered={summary['offered']} completed={summary['completed']} "
              f"goodput={summary['slo_goodput_rps']:.3f} rps p95={latency['p95']} ms "
              f"rejected={summary['rejected']} failed={summary['failed']} generator_dropped={summary['generator_dropped']}")
    saved_path = output if result["complete"] else Path(str(output) + ".partial.json")
    print(f"Saved {saved_path}" + (f" (incomplete: {result['incomplete_reason']})" if not result["complete"] else ""))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
