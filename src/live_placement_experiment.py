"""Bounded, in-process control of a normal HTTP gateway for D/B acceptance."""

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import time
from pathlib import Path
from dataclasses import asdict

import httpx
import uvicorn

from .live_placement_adapter import catalog_config
from .model_router import create_app
from .serving_config import load_config


def preflight(configs, scenario, budget):
    catalog, initial = catalog_config(configs, "D")
    if scenario not in {"round-trip", "compensation"}:
        raise ValueError("Unknown live experiment scenario.")
    # Initial two engines, one additional engine, traffic, drain, stop, recovery, cleanup.
    required = 720 + 360 + 90 + 180 + 30 + 30 + 58
    if budget < required or budget > 1800:
        raise ValueError(f"Experiment budget must be between {required} and 1800 seconds.")
    config_hashes = {name: hashlib.sha256(json.dumps(asdict(config), sort_keys=True,
        separators=(",", ":")).encode()).hexdigest() for name, config in configs.items()}
    return catalog, initial, {"mode": "live", "scenario": scenario, "source": "D",
        "routing_policy": catalog.policy, "routing_policy_source": "D",
        "config_semantic_sha256": config_hashes,
        "attempted_sequence": ["D", "B", "D"], "budget_seconds": budget,
        "gpu_count": 2, "added_worker": "small-1", "memory_reserve": 0.1,
        "startup_capacity_policy": "experimental-declared-budget-on-idle-gpu",
        "hardware_validated": False}


async def experiment(configs, scenario, budget, output):
    catalog, initial, packet = preflight(configs, scenario, budget)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summary = {"schema_version": 1, "status": "running", "packet": packet,
               "observed_placements": [], "checks": {}, "operations": [], "observations": []}

    def checkpoint():
        # Local disk; the Modal wrapper publishes this after the child exits.
        temporary = output / "summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, output / "experiment.json")

    for worker in catalog.workers:
        os.environ[worker.service_token_env] = secrets.token_urlsafe(32)
    token = secrets.token_urlsafe(32)
    os.environ["INFERENCE_API_TOKEN"] = token
    os.environ["ROUTING_BACKEND"] = "python"
    app = create_app(config=catalog, initial_workers=initial, placement_configs=configs)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000,
                                          workers=1, access_log=False))
    server.install_signal_handlers = lambda: None
    serving = asyncio.create_task(server.serve())
    traffic = None
    stop_traffic = asyncio.Event()
    deadline = asyncio.get_running_loop().time() + budget - 58
    checkpoint()
    try:
        async with asyncio.timeout_at(deadline):
            while not server.started:
                if serving.done():
                    await serving
                    raise RuntimeError("Gateway exited before startup.")
                await asyncio.sleep(0.1)
            manager = app.state.manager
            summary["observed_placements"].append(manager.active_placement)
            checkpoint()
            retained = {key: manager.workers[key].generation for key in initial}
            async with httpx.AsyncClient(base_url="http://127.0.0.1:8000",
                    headers={"authorization": f"Bearer {token}"}, timeout=180) as client:
                async def sample(label):
                    for name, model in configs["D"].models.items():
                        responses = await asyncio.gather(*(client.post("/v1/chat/completions", json={
                            "model": model.id, "messages": [{"role": "user", "content": "Say hello"}],
                            "max_tokens": 8, "temperature": 0})
                            for _ in range(2 if label == "B-attribution" and name == "small" else 1)))
                        for response in responses:
                            response.raise_for_status()
                            if response.json().get("model") != model.id:
                                raise RuntimeError("Serving returned the wrong model.")
                    summary["observations"].append({"phase": label, "at": time.time(),
                        "snapshot": manager.snapshot(), "requests": manager.metrics()["worker_requests"]})
                    checkpoint()

                async def ongoing():
                    while not stop_traffic.is_set():
                        await sample("during-transition")
                        await asyncio.sleep(0.1)

                await sample("baseline-D")
                traffic = asyncio.create_task(ongoing())
                adapter = app.state.placement_adapter
                from .placement_executor import PlacementExecutor
                executor = PlacementExecutor(configs)
                if scenario == "compensation":
                    # Reject activation after actual launch and identity verification.
                    original = manager.commit_placement

                    async def fail_activation(*args, **kwargs):
                        error = RuntimeError("Operator-selected activation failure injection.")
                        summary["failure_evidence"] = {
                            "type": type(error).__name__,
                            "phase": "post_readiness_activation",
                            "operation_id": "inject-add",
                            "message": str(error)[:256],
                        }
                        checkpoint()
                        raise error

                    manager.commit_placement = fail_activation
                    try:
                        await adapter.transition("B", operation_id="inject-add", deadline=deadline)
                        raise AssertionError("Failure injection unexpectedly succeeded.")
                    except RuntimeError as error:
                        if "failure injection" not in str(error):
                            raise
                    finally:
                        manager.commit_placement = original
                    summary["observed_placements"].append(manager.active_placement)
                    journal = json.loads(adapter._journal.read_text())
                    summary["checks"]["compensation"] = (
                        journal.get("epoch") == manager.lifecycle.epoch
                        and journal.get("operation_id") == "inject-add"
                        and journal.get("phase") == "rolled_back"
                        and not adapter._interrupted
                        and "inject-add" not in manager.placement_receipts
                        and await adapter._target_is_fresh("D", {})
                        and manager.workers["small-1"].state == "stopped")
                else:
                    summary["operations"].append(await executor.execute_live(
                        "B", adapter, operation_id="add-small-1", deadline=min(deadline, asyncio.get_running_loop().time() + 390)))
                    if summary["operations"][-1]["status"] != "succeeded":
                        raise RuntimeError("Addition did not succeed.")
                    summary["observed_placements"].append(manager.active_placement)
                    await sample("B")
                    if manager.workers["small-1"].requests["completed"] == 0:
                        for _ in range(8):
                            await sample("B-attribution")
                            if manager.workers["small-1"].requests["completed"]:
                                break
                    summary["checks"]["added_replica_served"] = manager.workers["small-1"].requests["completed"] > 0
                    summary["operations"].append(await executor.execute_live(
                        "D", adapter, operation_id="remove-small-1", deadline=min(deadline, asyncio.get_running_loop().time() + 210)))
                    summary["observed_placements"].append(manager.active_placement)
                    if summary["operations"][-1]["status"] != "succeeded":
                        raise RuntimeError("Removal did not succeed.")
                stop_traffic.set()
                await traffic
                traffic = None
                await sample("restored-D")
                summary["checks"]["retained_generations"] = all(
                    manager.workers[key].generation == generation for key, generation in retained.items())
                summary["checks"]["restored_D"] = manager.active_placement == "D" and manager.readiness()["ready"]
                if not all(summary["checks"].values()):
                    raise RuntimeError("Live acceptance checks failed.")
                summary["status"] = "pending"
    except BaseException as error:
        summary.update(status="incomplete", error={"type": type(error).__name__, "message": str(error)[:512]})
        checkpoint()
    finally:
        stop_traffic.set()
        if traffic:
            traffic.cancel()
            await asyncio.gather(traffic, return_exceptions=True)
        server.should_exit = True
        try:
            await asyncio.wait_for(serving, 58)
            manager = getattr(app.state, "manager", None)
            summary["cleanup"] = {"status": "complete" if manager and not manager.cleanup_pending
                and manager.lifecycle._lock_file is None else "unknown"}
        except BaseException as error:
            summary["cleanup"] = {"status": "unknown", "error": type(error).__name__}
        if summary["cleanup"]["status"] != "complete":
            summary["status"] = "incomplete"
        checkpoint()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-b", required=True)
    parser.add_argument("--config-d", required=True)
    parser.add_argument("--scenario", choices=["round-trip", "compensation"], default="round-trip")
    parser.add_argument("--budget", type=int, default=1568)
    parser.add_argument("--output")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    configs = {"B": load_config(args.config_b), "D": load_config(args.config_d)}
    _, _, packet = preflight(configs, args.scenario, args.budget)
    if args.preflight:
        print(json.dumps(packet, indent=2))
        return
    if not args.output:
        parser.error("--output is required for execution.")
    result = asyncio.run(experiment(configs, args.scenario, args.budget, args.output))
    print(json.dumps(result, indent=2))
    if result["status"] != "pending":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
