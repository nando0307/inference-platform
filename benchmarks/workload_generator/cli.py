"""CLI for validating, generating, inspecting, and replaying workload traces."""

import argparse
import asyncio
import json
import os
import hashlib
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter, sleep
from pathlib import Path

from .config import load_scenario
from .prompts import PromptProvider, load_tokenizers
from .executor import _request, replay_trace
from .gateway_compare import _runtime_versions_valid
from .recorder import write_results, summarize_results
from .trace import generate_trace, metadata, read_trace, write_trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--scenario", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--scenario", required=True)
    generate.add_argument("--output", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--trace", required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("--trace", required=True)
    replay.add_argument("--endpoint", required=True)
    replay.add_argument("--output", required=True)
    replay.add_argument("--max-inflight", type=int, default=None)
    replay.add_argument("--max-connections", type=int, default=None)
    replay.add_argument("--time-scale", type=float, default=1.0)
    replay.add_argument("--drain-timeout", type=float, default=180.0)
    replay.add_argument("--implementation", choices=("python", "rust"), default=None)
    replay.add_argument("--pair-number", type=int, choices=(1, 2, 3), default=None)
    replay.add_argument(
        "--config", default=None, help="Serving config bytes used by this gateway run."
    )
    replay.add_argument(
        "--rust-binary", default=None, help="Release binary to hash for a Rust run."
    )
    replay.add_argument("--source-commit", default=None)
    replay.add_argument(
        "--server-runtime-manifest",
        default=None,
        help="JSON with worker and implementation runtime versions; contains no secrets.",
    )
    args = parser.parse_args(argv)
    if args.command == "validate":
        scenario = load_scenario(args.scenario)
        print(
            json.dumps(
                {
                    "scenario": scenario.id,
                    "duration_s": scenario.duration_s,
                    "phases": len(scenario.phases),
                }
            )
        )
    elif args.command == "generate":
        scenario = load_scenario(args.scenario)
        records = generate_trace(
            scenario,
            prompt_provider=PromptProvider(
                corpus_id=scenario.prompt_corpus_id, tokenizers=load_tokenizers()
            ),
        )
        write_trace(records, metadata(scenario, records), args.output)
        print(
            json.dumps(
                {
                    "trace": args.output,
                    "requests": len(records),
                    "metadata": str(Path(args.output).with_suffix(".meta.json")),
                }
            )
        )
    elif args.command == "inspect":
        records = read_trace(args.trace)
        print(
            json.dumps(
                {
                    "trace": args.trace,
                    "requests": len(records),
                    "first_offset_s": records[0]["scheduled_offset_s"]
                    if records
                    else None,
                    "last_offset_s": records[-1]["scheduled_offset_s"]
                    if records
                    else None,
                }
            )
        )
    else:
        records = read_trace(args.trace)
        trace_meta = json.loads(
            Path(args.trace).with_suffix(".meta.json").read_text(encoding="utf-8")
        )
        if args.implementation is None:
            results = asyncio.run(
                replay_trace(
                    records,
                    args.endpoint,
                    auth_token=os.environ.get("INFERENCE_API_TOKEN"),
                    max_inflight=args.max_inflight or 64,
                    max_connections=args.max_connections or 64,
                    time_scale=args.time_scale,
                    drain_timeout_s=args.drain_timeout,
                    duration_s=trace_meta["duration_s"],
                )
            )
            write_results(results, args.output, intended_count=len(records))
            print(
                json.dumps(
                    {
                        "results": args.output,
                        "summary": summarize_results(
                            results, intended_count=len(records)
                        ),
                    }
                )
            )
            return 0
        if (
            not args.config
            or not args.server_runtime_manifest
            or (args.implementation == "rust" and not args.rust_binary)
        ):
            raise SystemExit(
                "Gateway replay requires --config, --server-runtime-manifest, and --rust-binary for Rust."
            )
        config_bytes = Path(args.config).read_bytes()
        config_data = json.loads(config_bytes)
        if (
            not isinstance(config_data, dict)
            or not isinstance(config_data.get("workers"), list)
            or not config_data["workers"]
            or any(
                not isinstance(row, dict)
                or not isinstance(row.get("id"), str)
                or not row["id"]
                or not isinstance(row.get("model"), str)
                or not row["model"]
                for row in config_data["workers"]
            )
        ):
            raise SystemExit(
                "Serving config must declare workers to verify before replay."
            )
        binary_hash = (
            hashlib.sha256(Path(args.rust_binary).read_bytes()).hexdigest()
            if args.rust_binary
            else None
        )
        manifest_bytes = Path(args.server_runtime_manifest).read_bytes()
        runtime_manifest = json.loads(manifest_bytes)
        if not _runtime_versions_valid(runtime_manifest, args.implementation) or (
            args.implementation == "rust"
            and runtime_manifest["gateway"]["rust"]["release_binary_sha256"]
            != binary_hash
        ):
            raise SystemExit(
                "Runtime manifest must contain worker and selected gateway version evidence."
            )
        hardware_observation = runtime_manifest.get("hardware")
        if not isinstance(hardware_observation, dict):
            raise SystemExit(
                "Runtime manifest must include a hardware observation (use an explicit unavailable/CPU-fixture record when applicable)."
            )
        if hardware_observation.get("kind") == "two-t4":
            configured_uuids = {row.get("gpu_uuid") for row in config_data["workers"]}
            observed_devices = hardware_observation.get("devices", [])
            observed_uuids = {
                row.get("uuid") for row in observed_devices if isinstance(row, dict)
            }
            if (
                len(configured_uuids) != 2
                or configured_uuids != observed_uuids
                or any(
                    row.get("name") != "Tesla T4"
                    for row in observed_devices
                    if isinstance(row, dict)
                )
            ):
                raise SystemExit(
                    "Runtime hardware observation does not match the two configured Tesla T4 devices."
                )
        max_inflight, max_connections = (
            args.max_inflight or 64,
            args.max_connections or 64,
        )
        settings = {
            "max_inflight": max_inflight,
            "max_connections": max_connections,
            "time_scale": args.time_scale,
            "drain_timeout_s": args.drain_timeout,
            "duration_s": trace_meta["duration_s"],
        }
        headers = (
            {"authorization": f"Bearer {os.environ['INFERENCE_API_TOKEN']}"}
            if os.environ.get("INFERENCE_API_TOKEN")
            else {}
        )

        async def snapshot(phase):
            import httpx

            async with httpx.AsyncClient(
                headers=headers, trust_env=False, timeout=5.0
            ) as client:
                phase_data = {}
                for endpoint in ("/health", "/ready", "/metrics"):
                    try:
                        response = await client.get(
                            args.endpoint.rstrip("/") + endpoint
                        )
                        phase_data[endpoint.lstrip("/")] = {
                            "status_code": response.status_code,
                            "body": response.json()
                            if response.status_code == 200
                            else None,
                        }
                    except (httpx.HTTPError, ValueError):
                        phase_data[endpoint.lstrip("/")] = {
                            "status_code": None,
                            "body": None,
                        }
                return phase_data

        deadline = perf_counter() + 300
        pre_snapshot = None
        while perf_counter() < deadline:
            pre_snapshot = asyncio.run(snapshot("pre"))
            if (
                pre_snapshot["health"]["status_code"] == 200
                and pre_snapshot["ready"]["status_code"] == 200
            ):
                break
            sleep(1)
        else:
            raise SystemExit(
                "Gateway did not become healthy and ready within 300 seconds."
            )
        metrics_body = pre_snapshot.get("metrics", {}).get("body") or {}
        configured_models = set(trace_meta.get("models", {}))
        ready_models = {
            model
            for model, value in (metrics_body.get("models", {}) or {}).items()
            if value.get("ready", 0) > 0
        }
        if configured_models and not configured_models.issubset(ready_models):
            raise SystemExit(
                "Gateway metrics do not report every trace model ready; refusing replay."
            )
        configured_workers = {
            worker["id"]: worker for worker in config_data.get("workers", [])
        }
        observed_workers = metrics_body.get("workers", {}) or {}
        missing_workers = sorted(set(configured_workers) - set(observed_workers))
        unready_workers = sorted(
            worker_id
            for worker_id, expected in configured_workers.items()
            if worker_id in observed_workers
            and (
                not isinstance(observed_workers[worker_id], dict)
                or observed_workers[worker_id].get("state") != "ready"
                or observed_workers[worker_id].get("model") != expected.get("model")
            )
        )
        if missing_workers or unready_workers:
            raise SystemExit(
                "Gateway metrics do not confirm configured workers ready: "
                + json.dumps(
                    {
                        "missing": missing_workers,
                        "unready_or_mismatched": unready_workers,
                    },
                    sort_keys=True,
                )
            )
        # Fixed unmeasured warmup: three validated completions per model.
        warmup_results = []
        warmup_origin = perf_counter()
        import httpx

        async def warmups():
            async with httpx.AsyncClient(
                headers=headers,
                trust_env=False,
                timeout=None,
                limits=httpx.Limits(max_connections=max_connections),
                follow_redirects=False,
            ) as client:
                for model_index, model in enumerate(sorted(configured_models)):
                    for index in range(3):
                        warmup_record = {
                            "request_id": f"warmup-{model_index}-{index}",
                            "scenario_id": "warmup",
                            "phase_id": "warmup",
                            "scheduled_offset_s": 0,
                            "model": model,
                            "model_revision": trace_meta["models"][model]["revision"],
                            "messages": [
                                {"role": "user", "content": "Reply with ready."}
                            ],
                            "max_tokens": 8,
                            "temperature": 0,
                            "top_p": 1,
                            "stream": False,
                            "request_timeout_s": 180,
                            "actual_prompt_tokens": None,
                        }
                        warmup_results.append(
                            await _request(
                                client, args.endpoint, warmup_record, warmup_origin
                            )
                        )

        asyncio.run(warmups())
        if any(row["status"] != "success" for row in warmup_results):
            failures = [
                {
                    "model": row["model"],
                    "status": row["status"],
                    "http_status": row["http_status"],
                    "error_code": row["error_code"],
                }
                for row in warmup_results
                if row["status"] != "success"
            ]
            raise SystemExit(
                "Unmeasured warmups failed; refusing replay: "
                + json.dumps(failures, sort_keys=True)
            )
        snapshot_data = {
            "pre": pre_snapshot,
            "warmups": [
                {
                    "model": row["model"],
                    "status": row["status"],
                    "http_status": row["http_status"],
                }
                for row in warmup_results
            ],
            "pre_ready": True,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if any(
            path.exists()
            for path in (
                output,
                output.with_suffix(".summary.json"),
                output.with_suffix(".run.json"),
            )
        ):
            raise FileExistsError("Result bundle already exists.")
        replay_started = datetime.now(timezone.utc).isoformat()
        replay_clock = perf_counter()
        partial_results = []
        interrupted = False
        partial_fd, partial_name = tempfile.mkstemp(
            prefix=f".{output.name}.partial-", dir=output.parent
        )
        partial_path = Path(partial_name)
        try:
            with os.fdopen(partial_fd, "w", encoding="utf-8") as partial_file:

                def record_result(row):
                    partial_file.write(json.dumps(row, sort_keys=True) + "\n")
                    partial_file.flush()
                    os.fsync(partial_file.fileno())
                    partial_results.append(row)

                try:
                    results = asyncio.run(
                        replay_trace(
                            records,
                            args.endpoint,
                            auth_token=os.environ.get("INFERENCE_API_TOKEN"),
                            max_inflight=max_inflight,
                            max_connections=max_connections,
                            time_scale=args.time_scale,
                            drain_timeout_s=args.drain_timeout,
                            duration_s=trace_meta["duration_s"],
                            on_result=record_result,
                        )
                    )
                except KeyboardInterrupt:
                    interrupted = True
                    results = partial_results
            replay_elapsed = perf_counter() - replay_clock
            post_snapshot = asyncio.run(snapshot("post"))
            snapshot_data["post"] = post_snapshot
            snapshot_data["post_ready"] = post_snapshot["ready"]["status_code"] == 200
            summary = summarize_results(results, intended_count=len(records))
            client_limited = summary["limited_by_client"]
            missing_or_pending = len(results) < len(records)
            try:
                source_commit = (
                    args.source_commit
                    or subprocess.check_output(
                        ["git", "rev-parse", "HEAD"],
                        text=True,
                        cwd=Path(__file__).resolve().parents[2],
                    ).strip()
                )
            except (OSError, subprocess.CalledProcessError):
                source_commit = args.source_commit
            packages = {}
            for package in ("httpx", "fastapi", "uvicorn", "torch", "vllm"):
                try:
                    packages[package] = version(package)
                except PackageNotFoundError:
                    packages[package] = None
            rustc_version = None
            try:
                rustc_version = subprocess.check_output(
                    ["rustc", "--version"], text=True
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                pass
            declared_workers = {
                worker["id"]: {
                    key: worker.get(key)
                    for key in ("model", "host", "gpu_uuid", "cuda_device", "endpoint")
                }
                for worker in config_data["workers"]
            }
            model_data = config_data.get("models", {})
            model_rows = (
                model_data.values() if isinstance(model_data, dict) else model_data
            )
            serving_model_revisions = {
                row["id"]: row.get("revision")
                for row in model_rows
                if isinstance(row, dict) and row.get("id")
            }
            endpoint_metrics = (
                snapshot_data.get("post", {}).get("metrics", {}).get("body", {}) or {}
            )
            endpoint_workers = endpoint_metrics.get("workers", {}) or {}
            ownership_values = []
            for worker in endpoint_workers.values():
                if not isinstance(worker, dict):
                    ownership_values.append(None)
                    continue
                active = worker.get("in_flight", worker.get("active"))
                queued = worker.get("queued")
                ownership_values.extend((active, queued))
            uncertain = endpoint_metrics.get("uncertain_requests", 0)
            snapshot_data["post_ownership_clear"] = (
                bool(endpoint_workers)
                and all(type(value) is int and value == 0 for value in ownership_values)
                and type(uncertain) is int
                and uncertain == 0
            )
            incomplete_reason = (
                "interrupted"
                if interrupted
                else "client_limited"
                if client_limited
                else "unfinished_requests"
                if missing_or_pending or len(results) != len(records)
                else "observation_window_not_completed"
                if replay_elapsed < trace_meta["duration_s"] / args.time_scale
                else "post_replay_readiness_lost"
                if not snapshot_data["post_ready"]
                else "ownership_not_drained"
                if not snapshot_data["post_ownership_clear"]
                else None
            )
            run_metadata = {
                "schema_version": 1,
                "implementation": args.implementation,
                "pair_number": args.pair_number,
                "source_commit": source_commit,
                "trace_id": trace_meta["trace_id"],
                "trace_sha256": hashlib.sha256(
                    Path(args.trace).read_bytes()
                ).hexdigest(),
                "trace_metadata_sha256": hashlib.sha256(
                    Path(args.trace).with_suffix(".meta.json").read_bytes()
                ).hexdigest(),
                "serving_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "declared_model_revisions": {
                    name: value["revision"]
                    for name, value in trace_meta["models"].items()
                },
                "serving_config_model_revisions": serving_model_revisions,
                "replay_settings": settings,
                "started_at": replay_started,
                "gateway_service_timeout_s": 120
                if args.implementation == "rust"
                else 180,
                "replay_elapsed_s": replay_elapsed,
                "full_observation_window": replay_elapsed
                >= trace_meta["duration_s"] / args.time_scale,
                "observed_runtime": {
                    "platform": platform.platform(),
                    "architecture": platform.machine(),
                    "python": platform.python_version(),
                    "rustc": rustc_version,
                    "packages": packages,
                },
                "rust_release_binary_sha256": binary_hash,
                "server_runtime_manifest": runtime_manifest,
                "server_runtime_manifest_sha256": hashlib.sha256(
                    manifest_bytes
                ).hexdigest(),
                "endpoint_snapshots": snapshot_data,
                "worker_identity_sources": {
                    "declared_from_serving_config": declared_workers,
                    "reported_by_gateway_metrics": {
                        key: {
                            field: worker.get(field)
                            for field in (
                                "model",
                                "revision",
                                "host",
                                "physical_gpu_uuid",
                                "gpu_uuid",
                                "cuda_device",
                                "state",
                            )
                            if field in worker
                        }
                        for key, worker in endpoint_workers.items()
                    },
                    "hardware_observation_from_runtime_manifest": runtime_manifest[
                        "hardware"
                    ],
                    "hardware_observation_source": "operator_supplied_runtime_manifest",
                    "independent_hardware_verification": False,
                },
                "client_limited": client_limited,
                "post_ownership_clear": snapshot_data["post_ownership_clear"],
                "complete": incomplete_reason is None,
                "incomplete_reason": incomplete_reason,
            }
            run_metadata["status"] = (
                "complete" if run_metadata["complete"] else "incomplete"
            )
            write_results(
                results,
                args.output,
                intended_count=len(records),
                run_metadata=run_metadata,
            )
            print(
                json.dumps(
                    {
                        "results": args.output,
                        "summary": summarize_results(
                            results, intended_count=len(records)
                        ),
                    }
                )
            )
        finally:
            partial_path.unlink(missing_ok=True)
    return 0
