"""Run one owner-isolated static-D, static-B, or adaptive D/B placement arm."""

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import socket
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import uvicorn

from benchmarks.adaptive_placement import AdaptiveController
from benchmarks.workload_generator.executor import _request, replay_trace
from benchmarks.workload_generator.recorder import summarize_results, write_results
from benchmarks.workload_generator.trace import read_trace
from src.live_placement_adapter import catalog_config
from src.model_router import create_app
from src.placement_executor import PlacementExecutor
from src.serving_config import load_config

EVENT_FIELDS = {"timestamp", "event", "worker", "generation", "request_id", "model",
                "operation_id", "phase", "outcome", "http_status", "error_code", "source",
                "target", "workers", "generations", "active", "queued", "pins", "placement_operation",
                "pid", "pgid", "ownership_proven", "termination_proven"}


def _private_dir(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(path, 0o700)
    return path


def _write_json(path, value):
    path = Path(path)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _versions():
    result = {}
    for package in ("python", "fastapi", "uvicorn", "httpx", "torch", "transformers", "vllm"):
        if package == "python":
            import platform
            result[package] = platform.python_version()
        else:
            try:
                result[package] = version(package)
            except PackageNotFoundError:
                result[package] = None
    return result


async def run_arm(*, trace_path, config_d_path, config_b_path, policy, block, output,
                  source_commit=None, runtime_manifest_path=None, engine_factory=None,
                  resource_probe=None, runtime_evidence_verifier=None,
                  max_inflight=64, max_connections=64):
    if policy not in {"static-d", "static-b", "adaptive"} or block not in (1, 2, 3):
        raise ValueError("Invalid placement policy or block number.")
    records = read_trace(trace_path)
    trace_meta = json.loads(Path(trace_path).with_suffix(".meta.json").read_text(encoding="utf-8"))
    raw_d, raw_b = Path(config_d_path).read_bytes(), Path(config_b_path).read_bytes()
    config_d, config_b = load_config(config_d_path), load_config(config_b_path)
    configs = {"D": config_d, "B": config_b}
    initial = "B" if policy == "static-b" else "D"
    catalog, initial_workers = catalog_config(configs, initial)
    if catalog.policy != "least-inflight":
        raise ValueError("Adaptive placement benchmark requires least-inflight routing.")
    configured_revisions = {model.id: model.revision for model in catalog.models.values()}
    trace_revisions = {model_id: data.get("revision")
                       for model_id, data in trace_meta.get("models", {}).items()}
    if trace_revisions != configured_revisions:
        raise ValueError("Trace model revisions differ from the serving configurations.")
    output = _private_dir(output)
    environment_keys = ["XDG_STATE_HOME", "ROUTING_BACKEND", "INFERENCE_API_TOKEN"] + [
        worker.service_token_env for worker in catalog.workers
    ]
    prior_environment = {key: os.environ.get(key) for key in environment_keys}
    state_root = output / "state"
    state_root.mkdir(mode=0o700)
    os.environ["XDG_STATE_HOME"] = str(state_root)
    os.environ["ROUTING_BACKEND"] = "python"
    os.environ["INFERENCE_API_TOKEN"] = secrets.token_urlsafe(32)
    for worker in catalog.workers:
        os.environ[worker.service_token_env] = secrets.token_urlsafe(32)
    events = []
    monitor_layout = False

    def observe(source):
        if (monitor_layout and source.get("event") in {"unready", "worker_failed", "cleanup_failed"}
                and source.get("worker") in manager.active_worker_ids):
            run_meta.setdefault("layout_health_failure", {
                "stage": "replay_event" if run_meta.get("measurement_origin_monotonic") is not None else "warmup_event",
                "event": source["event"], "worker": source["worker"],
                "timestamp": source["timestamp"]})
        row = {key: source[key] for key in EVENT_FIELDS if key in source}
        if len(events) < 200_000:
            events.append(row)

    app = create_app(config=catalog, initial_workers=initial_workers,
                     placement_configs=configs, worker_engine_factory=engine_factory,
                     placement_resource_probe=resource_probe,
                     placement_runtime_evidence_verifier=runtime_evidence_verifier,
                     manager_event_observer=observe)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, workers=1,
                                           access_log=False, log_level="warning"))
    server.install_signal_handlers = lambda: None
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(2048)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    async def serve_gateway():
        try:
            await server.serve(sockets=[listener])
        except SystemExit:
            # Uvicorn exits the process on lifespan startup failure; keep failure local to this arm.
            return

    server_task = asyncio.create_task(serve_gateway(), name="adaptive-benchmark-gateway")
    controller = None
    manager = None
    resource_task = None
    resource_stop = asyncio.Event()
    resource_samples = []
    results = []
    replay_task = None
    started_at = datetime.now(timezone.utc).isoformat()
    experiment_id = secrets.token_hex(8)
    run_meta = {
        "schema_version": 1, "policy": policy, "block": block, "complete": False,
        "incomplete_reason": "arm_interrupted_or_failed", "started_at": started_at,
        "experiment_id": experiment_id, "trace_id": trace_meta.get("trace_id"),
        "trace_sha256": _sha(Path(trace_path).read_bytes()),
        "trace_metadata_sha256": _sha(Path(trace_path).with_suffix(".meta.json").read_bytes()),
        "config_d_sha256": _sha(raw_d), "config_b_sha256": _sha(raw_b),
        "declared_model_revisions": trace_meta.get("models"),
        "runtime_versions": _versions(), "replay_settings": {
            "time_scale": 1.0, "max_inflight": max_inflight,
            "max_connections": max_connections, "drain_timeout_s": 0,
            "duration_s": trace_meta["duration_s"],
        },
        "source_commit": source_commit,
        "hardware_observation": None, "warmups": [],
    }
    if runtime_manifest_path:
        manifest_bytes = Path(runtime_manifest_path).read_bytes()
        manifest = json.loads(manifest_bytes)
        run_meta["runtime_manifest_sha256"] = _sha(manifest_bytes)
        run_meta["hardware_observation"] = manifest.get("hardware")
        run_meta["declared_model_revisions"] = manifest.get("declared_model_revisions", trace_meta.get("models"))
        run_meta["runtime_versions"] = manifest.get("runtime_versions", run_meta["runtime_versions"])
        run_meta["source_bundle_sha256"] = manifest.get("source_bundle_sha256")
    else:
        run_meta["hardware_observation"] = {"kind": "unavailable", "reason": "no runtime manifest supplied"}

    def layout_ok(stage):
        snapshot = manager.snapshot()
        lifecycle = manager.lifecycle.snapshot().get("workers", {})
        placement = manager.active_placement
        expected = {worker.id for worker in configs[placement].workers} if placement in configs else set()
        draining = (policy == "adaptive" and placement == "B" and controller is not None
                    and getattr(controller, "operation_task", None) is not None
                    and not controller.operation_task.done() and controller.policy.pending)
        healthy = bool(snapshot.get("ready") and expected
                       and manager.active_worker_ids == expected)
        worker_health = {}
        for worker_id in expected:
            worker = manager.workers.get(worker_id)
            state = snapshot.get("workers", {}).get(worker_id, {})
            life = lifecycle.get(worker_id, {})
            alive = worker is not None and worker.engine.is_alive()
            allowed_drain = draining and worker_id == "small-1" and state.get("state") in {"draining", "stopped"}
            worker_health[worker_id] = {"state": state.get("state"), "engine_alive": alive,
                                        "lifecycle_ready": life.get("ready"),
                                        "generation_matches": worker is not None and life.get("generation") == worker.generation}
            healthy = (healthy and (allowed_drain or state.get("state") == "ready" and alive
                       and life.get("ready") is True and life.get("draining") is False
                       and life.get("quarantined") is False
                       and worker_health[worker_id]["generation_matches"]))
        if not healthy:
            run_meta.setdefault("layout_health_failure", {
                "stage": stage, "placement": placement, "active_workers": sorted(manager.active_worker_ids),
                "worker_health": worker_health})
        return healthy and "layout_health_failure" not in run_meta

    try:
        deadline = asyncio.get_running_loop().time() + 420
        while not server.started:
            if server_task.done():
                await server_task
                raise RuntimeError("Gateway exited before startup.")
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Gateway startup timed out.")
            await asyncio.sleep(.05)
        manager = app.state.manager
        snapshot = manager.snapshot()
        expected_workers = {worker.id for worker in configs[initial].workers}
        run_meta["startup_snapshot"] = snapshot
        if (manager.active_placement != initial or manager.active_worker_ids != expected_workers
                or not layout_ok("startup")):
            raise RuntimeError("Initial placement and readiness were not verified.")
        if not await app.state.placement_adapter._target_is_fresh(initial, {}):
            run_meta["layout_health_failure"] = {"stage": "startup", "reason": "worker_health_unproven"}
            raise RuntimeError("Initial placement health was not verified.")
        monitor_layout = True
        import httpx
        token = os.environ["INFERENCE_API_TOKEN"]
        headers = {"authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers=headers,
                                     trust_env=False, follow_redirects=False, timeout=None) as client:
            warmups = []
            warmup_origin = time.perf_counter()
            for model in sorted(trace_meta["models"]):
                for index in range(3):
                    record = {"request_id": f"warmup-{model}-{index}", "scenario_id": "warmup",
                              "phase_id": "warmup", "scheduled_offset_s": 0, "model": model,
                              "messages": [{"role": "user", "content": "Reply with ready."}],
                              "max_tokens": 8, "temperature": 0, "top_p": 1, "stream": False,
                              "request_timeout_s": 180, "actual_prompt_tokens": None}
                    result = await _request(client, f"http://127.0.0.1:{port}", record, warmup_origin)
                    warmups.append(result)
                    evidence = {key: result.get(key) for key in
                                ("request_id", "model", "status", "http_status", "error_code", "server_request_id")}
                    run_meta["warmups"].append(evidence)
                    fd = os.open(output / "warmups.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8") as stream:
                        stream.write(json.dumps(evidence, sort_keys=True, allow_nan=False) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
            if any(row["status"] != "success" for row in warmups):
                raise RuntimeError("One or more unmeasured warmups failed.")

        manager.event_observer = observe
        manager_snapshot = manager.snapshot()
        run_meta["initial_snapshot"] = manager_snapshot
        run_meta["initial_snapshot_at_monotonic"] = time.perf_counter()
        if not layout_ok("post_warmup"):
            raise RuntimeError("Post-warmup placement and health were not verified.")
        if not await app.state.placement_adapter._target_is_fresh(initial, {}):
            run_meta["layout_health_failure"] = {"stage": "post_warmup", "reason": "worker_health_unproven"}
            raise RuntimeError("Post-warmup placement health was not verified.")
        for row in manager_snapshot.get("workers", {}).values():
            row.pop("error", None)
        executor = PlacementExecutor(configs)

        async def sample_resources_and_layout(origin):
            loop = asyncio.get_running_loop()
            next_tick = loop.time()
            while not resource_stop.is_set():
                if not layout_ok("replay_sample"):
                    return
                if policy == "adaptive":
                    await asyncio.sleep(1)
                    continue
                metrics = manager.metrics()
                devices = metrics.get("physical_gpus", [])
                resource_samples.append({
                    "at_s": loop.time() - origin,
                    "devices": [{key: row.get(key) for key in
                                 ("physical_gpu_uuid", "name", "utilization_percent",
                                  "memory_used_bytes", "memory_total_bytes", "telemetry")}
                                for row in devices],
                    "coverage_available": bool(devices) and all(
                        row.get("telemetry") == "available" for row in devices),
                })
                next_tick += 1
                delay = next_tick - loop.time()
                if delay <= 0:
                    next_tick = loop.time() + 1
                    delay = 1
                try:
                    await asyncio.wait_for(resource_stop.wait(), delay)
                except TimeoutError:
                    pass

        def replay_started(origin):
            nonlocal controller, resource_task
            run_meta["measurement_origin_monotonic"] = origin
            if policy == "adaptive":
                controller = AdaptiveController(manager, app.state.placement_adapter, executor,
                                                experiment_id=experiment_id, block=block,
                                                origin=origin)
                controller.start()
            resource_task = asyncio.create_task(sample_resources_and_layout(origin),
                                                name="placement-resource-sampler")

        def on_result(row):
            request_id = row.get("server_request_id")
            if request_id:
                joined = [event for event in events if event.get("request_id") == request_id]
                queued = next((event for event in joined if event.get("event") == "queued"), None)
                admitted = next((event for event in joined if event.get("event") == "admitted"), None)
                if queued and admitted and type(queued.get("timestamp")) in (int, float) and type(admitted.get("timestamp")) in (int, float):
                    row["queue_wait_ms"] = (admitted["timestamp"] - queued["timestamp"]) * 1000
            results.append(row)

        replay_task = asyncio.create_task(replay_trace(
            records, f"http://127.0.0.1:{port}", auth_token=token,
            max_inflight=max_inflight, max_connections=max_connections,
            time_scale=1.0, drain_timeout_s=0,
            duration_s=trace_meta["duration_s"], on_result=on_result,
            on_start=replay_started))
        await asyncio.sleep(0)
        watched = {task for task in (replay_task, resource_task) if task is not None}
        if controller is not None and controller.task is not None:
            watched.add(controller.task)
        done, _ = await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
        if replay_task not in done:
            replay_task.cancel()
            await asyncio.gather(replay_task, return_exceptions=True)
            if resource_task in done and not resource_task.cancelled() and resource_task.exception():
                await resource_task
            run_meta["incomplete_reason"] = (
                "layout_health_unproven" if run_meta.get("layout_health_failure")
                else "controller_safety_unproven")
            raise RuntimeError("Benchmark placement or controller safety is unproven.")
        results = await replay_task
        resource_stop.set()
        if resource_task is not None:
            await resource_task
        if controller is not None:
            await controller.close()
            run_meta["controller_decisions"] = controller.decisions
            run_meta["operations"] = controller.operations
            run_meta["resource_samples"] = controller.resource_samples
            run_meta["adaptive_exercised"] = any(op["status"] == "succeeded" for op in controller.operations)
            run_meta["controller_failure"] = controller.failure
        else:
            run_meta["resource_samples"] = resource_samples
        layout_ok("post_replay")
        monitor_layout = False
        post_snapshot = manager.metrics()
        run_meta["final_snapshot"] = manager.snapshot()
        run_meta["lifecycle_snapshot"] = manager.lifecycle.snapshot()
        run_meta["observed_worker_identity"] = {
            f"{worker_id}:{generation}": {
                key: identity.get(key) for key in
                ("worker", "generation", "cuda_ordinal", "gpu_uuid", "model",
                 "pid", "pgid", "start_ticks", "evidence_source")
            }
            for (worker_id, generation), identity in manager.runtime_identity.items()
        }
        run_meta["observed_hardware_identity"] = {
            "kind": (run_meta.get("hardware_observation") or {}).get("kind"),
            "devices": sorted((row.get("uuid"), row.get("name"))
                              for row in (run_meta.get("hardware_observation") or {}).get("devices", [])),
            "provenance": "Modal CUDA ordinal mapping and nvidia-smi" if runtime_manifest_path else "unavailable",
        }
        run_meta["final_metrics"] = post_snapshot
        run_meta["trace_window_exhausted"] = any(
            row.get("error_code") == "trace_window_exhausted"
            or type(row.get("completion_offset_s")) in (int, float)
            and row["completion_offset_s"] >= trace_meta["duration_s"]
            for row in results)
        run_meta["complete"] = (len(results) == len(records)
                                 and not any(row.get("status") == "not_submitted" for row in results)
                                 and not run_meta["trace_window_exhausted"]
                                 and not run_meta.get("controller_failure")
                                 and not run_meta.get("layout_health_failure"))
        run_meta["client_limited"] = summarize_results(results, intended_count=len(records))["limited_by_client"]
        run_meta["incomplete_reason"] = (None if run_meta["complete"] else
                                         "controller_operation_failed" if run_meta.get("controller_failure") else
                                         "layout_health_unproven" if run_meta.get("layout_health_failure") else
                                         "trace_window_exhausted" if run_meta["trace_window_exhausted"] else
                                         "missing_or_not_submitted_results")
        run_meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    except BaseException as error:
        if replay_task is not None and not replay_task.done():
            replay_task.cancel()
            await asyncio.gather(replay_task, return_exceptions=True)
        run_meta["error_code"] = type(error).__name__
        run_meta["finished_at"] = datetime.now(timezone.utc).isoformat()
        if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)):
            run_meta["incomplete_reason"] = "interrupted"
        raise
    finally:
        try:
            resource_stop.set()
            if resource_task is not None and not resource_task.done():
                try:
                    await asyncio.wait_for(resource_task, timeout=5)
                except (TimeoutError, Exception):
                    resource_task.cancel()
                    await asyncio.gather(resource_task, return_exceptions=True)
            if controller is not None:
                try:
                    await controller.close()
                except (Exception, asyncio.CancelledError) as error:
                    run_meta["controller_failure"] = controller.failure or {"reason_code": type(error).__name__}
                    run_meta["complete"] = False
                run_meta.setdefault("controller_failure", controller.failure)
                run_meta.setdefault("controller_decisions", controller.decisions)
                run_meta.setdefault("operations", controller.operations)
                run_meta.setdefault("resource_samples", controller.resource_samples)
            server.should_exit = True
            try:
                await asyncio.wait_for(server_task, timeout=58)
            except (TimeoutError, Exception):
                server_task.cancel()
                await asyncio.gather(server_task, return_exceptions=True)
            listener.close()
            cleanup = {
                "gateway_terminated": server_task.done(),
                "manager_shutdown_incomplete": getattr(manager, "shutdown_incomplete", True),
                "lifecycle_lock_released": manager is not None and manager.lifecycle._lock_file is None,
                "worker_states": ({worker_id: worker.state for worker_id, worker in manager.workers.items()}
                                  if manager is not None else None),
                "worker_processes_alive": ({worker_id: worker.engine.is_alive()
                                            for worker_id, worker in manager.workers.items()}
                                           if manager is not None else None),
                "lifecycle_pins": len(manager.lifecycle.pins) if manager is not None else None,
                "quarantined_workers": sorted(manager.lifecycle.quarantined) if manager is not None else None,
            }
            cleanup["complete"] = bool(
                cleanup["gateway_terminated"] and not cleanup["manager_shutdown_incomplete"]
                and cleanup["lifecycle_lock_released"]
                and cleanup["worker_states"] is not None
                and all(state == "stopped" for state in cleanup["worker_states"].values())
                and cleanup["worker_processes_alive"] is not None
                and not any(cleanup["worker_processes_alive"].values())
                and cleanup["lifecycle_pins"] == 0 and not cleanup["quarantined_workers"]
            )
            run_meta["cleanup_completed_offset_s"] = (
                time.perf_counter() - run_meta["measurement_origin_monotonic"]
                if run_meta.get("measurement_origin_monotonic") is not None else None)
            run_meta["cleanup"] = cleanup
            run_meta["cleanup_proven"] = cleanup["complete"]
            if not cleanup["complete"]:
                run_meta["complete"] = False
                run_meta["incomplete_reason"] = "gateway_cleanup_unproven"
            run_meta["event_log_complete"] = len(events) < 200_000
            _write_json(output / "events.json", events)
            write_results(results, output / "results.jsonl", intended_count=len(records), run_metadata=run_meta)
        finally:
            for key, value in prior_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    return {"output": str(output), "policy": policy, "block": block,
            "complete": run_meta["complete"], "result_count": len(results),
            "adaptive_exercised": run_meta.get("adaptive_exercised")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--config-d", required=True)
    parser.add_argument("--config-b", required=True)
    parser.add_argument("--policy", choices=("static-d", "static-b", "adaptive"), required=True)
    parser.add_argument("--block", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--runtime-manifest")
    args = parser.parse_args(argv)
    result = asyncio.run(run_arm(trace_path=args.trace, config_d_path=args.config_d,
                                 config_b_path=args.config_b, policy=args.policy,
                                 block=args.block, output=args.output,
                                 source_commit=args.source_commit,
                                 runtime_manifest_path=args.runtime_manifest))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
