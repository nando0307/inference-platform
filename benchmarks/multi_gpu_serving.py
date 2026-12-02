"""Run the matched eight-case protocol against an approved static A-D serving deployment."""

import argparse
import asyncio
import json
import os
import signal
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx

from benchmarks.client import _load_workload, _summary, run_request
from benchmarks.common import environment
from src.serving_config import load_config
from src.vllm_engine import HIGH_MODEL, LOW_MODEL

SHORT = "short-input-short-output"
LONG = "long-input-long-output"
REPEATS = 5
WARMUPS = 2
BURST = 8
MIXED_PER_MODEL = 4
LIFECYCLE_POLL_TIMEOUT = 30.0
# Uvicorn re-raises a captured SIGTERM after graceful teardown, so an orderly stop
# reports -15. It is only accepted alongside confirmed worker shutdown; every other
# nonzero status and an unknown status remain failures.
GRACEFUL_EXIT_STATUSES = (0, -15)


def _save_protocol(path, artifact, *, update=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(payload)
        if update:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _lifecycle(before_metrics, expected_workers, shutdown):
    startup = {
        "gateway_uptime_seconds": before_metrics.get("uptime_seconds"),
        "worker_ready_seconds_after_start": {
            name: row.get("ready_seconds_after_start")
            for name, row in before_metrics.get("workers", {}).items()},
    }
    worker_ready = startup["worker_ready_seconds_after_start"]
    workers_stopped = shutdown["workers_stopped"]
    return {
        "startup": startup,
        "cleanup": {"gateway_exit_status": shutdown["gateway_exit_status"],
                    "workers_stopped": workers_stopped},
        "complete": (
            bool(expected_workers)
            and set(worker_ready) == set(expected_workers)
            and all(isinstance(value, (int, float)) for value in worker_ready.values())
            and isinstance(startup["gateway_uptime_seconds"], (int, float))
            and shutdown["gateway_exit_status"] in GRACEFUL_EXIT_STATUSES
            and set(workers_stopped) == set(expected_workers)
            and all(workers_stopped.values())
        ),
    }


async def _shutdown_evidence(config, *, gateway_pgid=None, expected_gateway_exit_status=None):
    if gateway_pgid is not None:
        if (type(gateway_pgid) is not int or gateway_pgid <= 0
                or expected_gateway_exit_status not in GRACEFUL_EXIT_STATUSES):
            raise ValueError("Gateway process-group handoff is invalid.")
        answer = await asyncio.to_thread(
            input, f"Type STOP-GATEWAY to stop gateway process group {gateway_pgid}: ")
        if answer.strip() != "STOP-GATEWAY":
            raise RuntimeError("Gateway shutdown was not confirmed.")
        os.killpg(gateway_pgid, signal.SIGTERM)
        exit_status = expected_gateway_exit_status
    else:
        await asyncio.to_thread(input, "Press Enter once the gateway process has exited: ")
        try:
            exit_status = int((await asyncio.to_thread(
                input, "Enter that gateway process exit status (0 means orderly shutdown; "
                       "-15 is orderly teardown after SIGTERM): ")).strip())
        except ValueError:
            exit_status = None
    stopped = {}
    async with httpx.AsyncClient(timeout=5, trust_env=False) as probe:
        for worker in config.workers:
            token = os.environ.get(worker.service_token_env)
            worker_headers = {"authorization": f"Bearer {token}"} if token else {}
            deadline = perf_counter() + LIFECYCLE_POLL_TIMEOUT
            stopped[worker.id] = False
            while perf_counter() < deadline:
                try:
                    await probe.get(worker.endpoint.rstrip("/") + "/health", headers=worker_headers)
                except httpx.HTTPError:
                    stopped[worker.id] = True
                    break
                await asyncio.sleep(0.1)
    return {"gateway_exit_status": exit_status, "workers_stopped": stopped}


def _partition_by_model(rows, failed_model):
    affected = [row for row in rows if row["model"] == failed_model]
    unaffected = [row for row in rows if row["model"] != failed_model]
    return affected, unaffected


def _planned_case_names():
    return [f"{model}: {label} prompt/output"
            for model in (LOW_MODEL, HIGH_MODEL) for label in ("short", "long")] + [
        "small: simultaneous same-model burst", "large: simultaneous same-model burst",
        "mixed small+large concurrent traffic", "replica/failure isolation"]


async def _run_protocol(url, placement, config, small, large, failure_worker, output,
                       run_id, fault_worker_pgid=None, gateway_pgid=None,
                       expected_gateway_exit_status=None):
    parsed_url = httpx.URL(url)
    if (parsed_url.scheme not in {"http", "https"} or not parsed_url.host
            or parsed_url.username or parsed_url.password or parsed_url.path not in ("", "/")
            or parsed_url.query or parsed_url.fragment):
        raise ValueError("Server URL must be a credential-free HTTP(S) origin.")
    if placement != config.placement:
        raise ValueError("Selected placement does not match the serving config.")
    workloads = {LOW_MODEL: _load_workload(small), HIGH_MODEL: _load_workload(large)}
    for model, workload in workloads.items():
        if workload["model"] != model:
            raise ValueError("Workload file does not match its selected model.")
        expected = next(row.revision for row in config.models.values() if row.id == model)
        if workload["model_revision"] != expected or workload["tokenizer_revision"] != expected:
            raise ValueError("Workload model and tokenizer revisions must match the serving config.")
    expected_failure = {"A": "large-1", "B": "small-1", "C": "large-1", "D": "small-0"}[placement]
    if failure_worker != expected_failure:
        raise ValueError(f"Case 8 requires failure of configured worker {expected_failure} for placement {placement}.")
    failed_config = next(worker for worker in config.workers if worker.id == failure_worker)
    other_model = HIGH_MODEL if failed_config.model == LOW_MODEL else LOW_MODEL
    artifact = {
        "schema_version": 1, "experiment": "static-multi-gpu-serving",
        "run_id": run_id, "status": "running", "placement": placement,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {"environment": environment(), "url": url,
                    "models": {model: {"revision": workload["model_revision"],
                                       "tokenizer_revision": workload["tokenizer_revision"],
                                       "chat_template_sha256": workload["chat_template_sha256"]}
                               for model, workload in workloads.items()}},
        "schedule": {"warmups_per_short_long_case": WARMUPS, "measured_repeats": REPEATS,
                     "same_model_burst": BURST, "mixed_requests_per_model": MIXED_PER_MODEL,
                     "sampling": {"temperature": 0, "top_p": 1},
                     "case_8_worker": failure_worker},
        "cases": [{"name": name, "status": "incomplete", "rows": []}
                  for name in _planned_case_names()], "checks": {},
    }
    _save_protocol(output, artifact)
    auth = os.environ.get("INFERENCE_API_TOKEN")
    headers = {"authorization": f"Bearer {auth}"} if auth else {}
    async with httpx.AsyncClient(timeout=180, headers=headers, trust_env=False,
                                 limits=httpx.Limits(max_connections=BURST, max_keepalive_connections=BURST)) as client:
        before = await client.get(url.rstrip("/") + "/ready")
        before_metrics = (await client.get(url.rstrip("/") + "/metrics")).json()
        if (before.status_code != 200
                or before_metrics.get("workers", {}).get(failure_worker, {}).get("state") != "ready"):
            raise RuntimeError("The selected failure worker must be ready before the benchmark starts.")
        artifact["case_8_worker_ready_before_run"] = True
        case_index = 0
        async def execute(name, targets, *, passes, warmups=0, concurrent=False):
            nonlocal case_index
            rows = []
            started = None
            entry = {"name": name, "status": "incomplete", "rows": rows}
            try:
                for phase, count in (("warmup", warmups), ("measured", REPEATS if warmups else 1)):
                    if phase == "measured":
                        started = perf_counter()
                    for iteration in range(1, count + 1):
                        calls = [run_request(client, url, workloads[model], case, phase, iteration)
                                 for model, case in targets]
                        if concurrent:
                            rows.extend(await asyncio.gather(*calls))
                        else:
                            for call in calls:
                                rows.append(await call)
                elapsed = perf_counter() - started if started is not None else 0
                entry["elapsed_seconds"] = elapsed
                entry["summary"] = _summary(rows, elapsed)
                entry["status"] = "pass" if passes(entry) else "fail"
            except BaseException as error:
                entry["error_type"] = type(error).__name__
                artifact["cases"][case_index] = entry
                artifact["status"] = "incomplete"
                _save_protocol(output, artifact, update=True)
                raise
            artifact["cases"][case_index] = entry
            _save_protocol(output, artifact, update=True)
            case_index += 1
            return entry

        singles = {}
        for model in (LOW_MODEL, HIGH_MODEL):
            workload = workloads[model]
            selected = {case["name"]: case for case in workload["cases"]}
            for label, case_name in (("short", SHORT), ("long", LONG)):
                case = {**selected[case_name], "model": model,
                        "model_revision": workload["model_revision"]}
                entry = await execute(
                    f"{model}: {label} prompt/output", [(model, case)], warmups=WARMUPS,
                    passes=lambda result: result["summary"]["successes"] == REPEATS)
                singles[(model, label)] = (workload, case)
                artifact["checks"][f"single_{'small' if model == LOW_MODEL else 'large'}_{label}"] = entry["summary"]["successes"] == REPEATS

        for model, label in ((LOW_MODEL, "small"), (HIGH_MODEL, "large")):
            workload, case = singles[(model, "short")]
            targets = [(model, case)] * BURST
            entry = await execute(
                f"{label}: simultaneous same-model burst", targets, concurrent=True,
                passes=lambda result: result["summary"]["successes"] + result["summary"]["rejections"] == BURST)
            artifact["checks"][f"burst_{label}_bounded"] = (entry["summary"]["successes"] + entry["summary"]["rejections"] == BURST)

        mixed = [*([(LOW_MODEL, singles[(LOW_MODEL, "short")][1])] * MIXED_PER_MODEL),
                 *([(HIGH_MODEL, singles[(HIGH_MODEL, "short")][1])] * MIXED_PER_MODEL)]
        mixed_entry = await execute(
            "mixed small+large concurrent traffic", mixed, concurrent=True,
            passes=lambda result: len(result["rows"]) == 2 * MIXED_PER_MODEL
            and all(row["status"] == "success" for row in result["rows"]))
        artifact["checks"]["mixed_model_identity"] = (
            len(mixed_entry["rows"]) == 2 * MIXED_PER_MODEL
            and all(row["status"] == "success" for row in mixed_entry["rows"])
        )

        failed_process = before_metrics.get("workers", {}).get(failure_worker, {}).get("process", {})
        process_group = failed_process.get("pgid")
        print(f"Case 8: stop worker {failure_worker} at {failed_config.endpoint}; do not stop the gateway.")
        if fault_worker_pgid is not None:
            if (type(fault_worker_pgid) is not int or fault_worker_pgid <= 0
                    or fault_worker_pgid != process_group):
                raise ValueError("Fault process group does not match the selected worker's live process group.")
            answer = await asyncio.to_thread(
                input, f"Type STOP to send SIGTERM to the selected worker process group {fault_worker_pgid}: ")
            if answer.strip() != "STOP":
                raise RuntimeError("Manual fault injection was not confirmed.")
            os.killpg(fault_worker_pgid, signal.SIGTERM)
        else:
            if type(process_group) is int and process_group > 0:
                print(f"Stop its owned vLLM process group from another terminal: kill -TERM -- -{process_group}")
            await asyncio.to_thread(input, "Wait until /metrics reports this worker unavailable; then press Enter: ")
        unready_deadline = perf_counter() + LIFECYCLE_POLL_TIMEOUT
        while perf_counter() < unready_deadline:
            ready = await client.get(url.rstrip("/") + "/ready")
            initial_metrics = (await client.get(url.rstrip("/") + "/metrics")).json()
            if initial_metrics.get("workers", {}).get(failure_worker, {}).get("state") != "ready":
                break
            await asyncio.sleep(0.1)
        initial = ready.json()
        artifact["case_8_before"] = initial
        if ready.status_code == 200 and initial_metrics.get("workers", {}).get(failure_worker, {}).get("state") == "ready":
            raise RuntimeError("Selected failure worker is still ready; case 8 was not run.")
        failed_ready = initial_metrics.get("models", {}).get(failed_config.model, {}).get("ready", 0)
        should_retain = placement in {"B", "C"}
        artifact["case_8_expectation"] = "same-model replica remains routable" if should_retain else "model returns 503; no substitution to the idle/dedicated other GPU"
        failure_targets = [(failed_config.model, singles[(failed_config.model, "short")][1]),
                          (other_model, singles[(other_model, "short")][1])]
        def case8_pass(result):
            affected, unaffected = _partition_by_model(result["rows"], failed_config.model)
            worker_unavailable = initial_metrics.get("workers", {}).get(failure_worker, {}).get("state") == "unavailable"
            expected_availability = (
                failed_ready > 0 and bool(affected)
                and all(row["status"] == "success" for row in affected)
                if should_retain else failed_ready == 0 and bool(affected)
                and all(row["http_status"] == 503 for row in affected))
            return (worker_unavailable and expected_availability and bool(unaffected)
                    and all(row["status"] == "success" for row in unaffected))

        failure_entry = await execute(
            "replica/failure isolation", failure_targets, concurrent=True, passes=case8_pass)
        affected, unaffected = _partition_by_model(failure_entry["rows"], failed_config.model)
        artifact["checks"]["case_8_worker_unready"] = initial_metrics.get("workers", {}).get(failure_worker, {}).get("state") == "unavailable"
        artifact["checks"]["case_8_expected_availability"] = (
            failed_ready > 0 and bool(affected) and all(row["status"] == "success" for row in affected)
            if should_retain else failed_ready == 0 and bool(affected) and all(row["http_status"] == 503 for row in affected)
        )
        artifact["checks"]["case_8_other_model_unaffected"] = bool(unaffected) and all(row["status"] == "success" for row in unaffected)
        artifact["metrics_after"] = (await client.get(url.rstrip("/") + "/metrics")).json()

        if gateway_pgid is not None:
            print("The runner owns the gateway. Confirm STOP-GATEWAY when prompted to terminate it cleanly.")
        else:
            print("Lifecycle: stop the gateway with its configured stop signal now.")
        artifact["lifecycle"] = _lifecycle(
            before_metrics, [worker.id for worker in config.workers],
            await _shutdown_evidence(
                config, gateway_pgid=gateway_pgid,
                expected_gateway_exit_status=expected_gateway_exit_status))
        artifact["checks"]["lifecycle_evidence"] = artifact["lifecycle"]["complete"]

    artifact["status"] = "completed" if all(artifact["checks"].values()) else "failed"
    _save_protocol(output, artifact, update=True)
    return artifact


async def run_protocol(url, placement, config, small, large, failure_worker, output,
                       fault_worker_pgid=None, gateway_pgid=None,
                       expected_gateway_exit_status=None):
    run_id = uuid.uuid4().hex
    try:
        return await _run_protocol(
            url, placement, config, small, large, failure_worker, output, run_id,
            fault_worker_pgid=fault_worker_pgid, gateway_pgid=gateway_pgid,
            expected_gateway_exit_status=expected_gateway_exit_status)
    except BaseException:
        path = Path(output)
        if path.exists():
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if artifact.get("run_id") == run_id:
                artifact["status"] = "incomplete"
                _save_protocol(path, artifact, update=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--small-workload", required=True)
    parser.add_argument("--large-workload", required=True)
    parser.add_argument("--failure-worker", required=True,
                        help="Configured worker to stop during the explicit case 8 fault confirmation.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fault-worker-pgid", type=int,
                        help="Manual mode: require typing STOP before signaling this selected worker group.")
    parser.add_argument("--gateway-pgid", type=int,
                        help="Runner-owned gateway group to stop after explicit STOP-GATEWAY confirmation.")
    parser.add_argument("--expected-gateway-exit-status", type=int,
                        help="Expected status recorded after SIGTERM; the runner verifies the observed status.")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("Case 8 requires an interactive terminal for manual worker fault injection.")
    config = load_config(args.config)
    if Path(args.output).exists():
        parser.error("Output already exists; select a new artifact path.")
    try:
        result = asyncio.run(run_protocol(args.url, config.placement, config,
            args.small_workload, args.large_workload, args.failure_worker, args.output,
            fault_worker_pgid=args.fault_worker_pgid, gateway_pgid=args.gateway_pgid,
            expected_gateway_exit_status=args.expected_gateway_exit_status))
    except (OSError, ValueError, httpx.HTTPError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps({"status": result["status"], "placement": result["placement"],
                      "checks": result["checks"], "output": args.output}, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
