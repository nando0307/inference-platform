"""Explicitly approved, bounded two-T4 live placement experiment."""

import asyncio
import csv
import json
from concurrent.futures import Future
from threading import Lock, Thread
import os
import re
import importlib.metadata
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import modal

import modal_two_gpu_validation as static

app = modal.App("inference-live-placement")
BUDGET = 1568
PROVIDER_TIMEOUT = 1628
FINAL_CHECKPOINT_RESERVE = 10
LOCAL_PROVIDER_STOP = 58
LOCAL_SUMMARY_RESERVE = 5
CHECKPOINT_INTERVAL = 5


@app.function(image=static.image, gpu="T4:2", cpu=4, memory=8192,
              max_containers=1, min_containers=0, scaledown_window=2,
              timeout=PROVIDER_TIMEOUT, retries=0,
              volumes={"/opt/huggingface": static.cache_volume,
                       "/opt/validation-runs": static.result_volume})
def validate(scenario: str, repository_sha: str, source_hash: str):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = static.RUN_ROOT / run_id
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(run_dir, 0o700)
    deadline = time.monotonic() + BUDGET
    summary = {
        "schema_version": 1, "acceptance_id": "live-db-t4-v2", "run_id": run_id,
        "mode": "live", "scenario": scenario,
        "attempted_sequence": ["D", "B", "D"],
        "status": "incomplete", "repository_sha": repository_sha,
        "source_bundle_sha256": source_hash, "modal_client_version": getattr(modal, "__version__", None),
        "python_version": sys.version, "checks": {}, "provider_termination": {"status": "unknown"},
        "evidence_commit": "unknown", "cleanup": {"status": "unknown"},
    }
    child = None
    checkpoint_lock = Lock()

    def save_atomic(path, payload):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".live-placement-", dir=path.parent)
        tmp = Path(name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2, allow_nan=False, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
            os.chmod(path, 0o600)
            fd_dir = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd_dir)
            finally:
                os.close(fd_dir)
        finally:
            tmp.unlink(missing_ok=True)

    def checkpoint():
        remaining = deadline - time.monotonic()
        commit_async = getattr(static.result_volume.commit, "aio", None)
        if remaining <= 0:
            summary["evidence_commit"] = "unknown"
            raise TimeoutError("remote_experiment_deadline_expired")
        if commit_async is None or not checkpoint_lock.acquire(blocking=False):
            summary["evidence_commit"] = "unknown"
            return False
        summary["evidence_commit"] = "commit_pending"
        snapshot = json.loads(json.dumps(summary, allow_nan=False))
        written = Future()

        def persist():
            try:
                save_atomic(run_dir / "summary-v1.json", snapshot)
                asyncio.run(asyncio.wait_for(commit_async(), timeout=min(FINAL_CHECKPOINT_RESERVE, remaining)))
            except BaseException as error:
                checkpoint_lock.release()
                written.set_exception(error)
            else:
                checkpoint_lock.release()
                written.set_result(True)

        Thread(target=persist, daemon=True).start()
        try:
            written.result(timeout=max(0, min(FINAL_CHECKPOINT_RESERVE, deadline - time.monotonic())))
        except BaseException as error:
            summary["evidence_commit"] = "unknown"
            summary["evidence_commit_error"] = type(error).__name__
            if time.monotonic() >= deadline:
                raise TimeoutError("remote_experiment_deadline_expired") from None
            return False
        if time.monotonic() >= deadline:
            summary["evidence_commit"] = "unknown"
            raise TimeoutError("remote_experiment_deadline_expired")
        summary["evidence_commit"] = "committed"
        return True

    def group_members(group_ids):
        members = {int(group): [] for group in group_ids if type(group) is int and group > 1}
        try:
            entries = list(Path("/proc").iterdir())
        except OSError:
            return None
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                pid, pgid = int(entry.name), int(fields[2])
            except (OSError, ValueError, IndexError):
                continue
            if pgid in members:
                members[pgid].append(pid)
        return members

    def gpu_compute_processes(timeout):
        completed = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, check=True)
        rows = []
        for pid, gpu_uuid in csv.reader(completed.stdout.splitlines()):
            rows.append({"pid": int(pid.strip()), "gpu_uuid": gpu_uuid.strip()})
        return rows

    def observe_cleanup():
        progress_file = run_dir / "local" / "experiment.json"
        if progress_file.exists():
            payload = json.loads(progress_file.read_text(encoding="utf-8"))
            summary["experiment"] = payload
            summary["checks"] = payload.get("checks", {})
            summary["child_cleanup"] = payload.get("cleanup", {"status": "unknown"})
        identities = summary.get("experiment", {}).get("worker_runtime_identity", {})
        worker_groups = {row.get("pgid") for row in identities.values()
                         if isinstance(row, dict) and type(row.get("pgid")) is int and row["pgid"] > 1}
        members = group_members(worker_groups | {child.pid})
        summary["cleanup_observation"] = {"process_groups": members}
        try:
            gpu_processes = gpu_compute_processes(max(0.1, min(5, deadline - time.monotonic())))
        except (OSError, subprocess.SubprocessError, ValueError, csv.Error) as error:
            gpu_processes = None
            summary["cleanup_observation"]["gpu_process_observation_error"] = type(error).__name__
        summary["cleanup_observation"]["gpu_compute_processes"] = gpu_processes
        child_cleanup = summary.get("child_cleanup", {})
        stopped_normally = child.returncode == 0 or (
            child.returncode == -15 and summary.get("runner_requested_child_stop") is True
            and isinstance(summary.get("child_stop"), dict)
            and summary["child_stop"].get("stopped") is True)
        summary["cleanup"] = {
            "status": "complete" if (
                stopped_normally and members is not None
                and all(not pids for pids in members.values())
                and gpu_processes == []
                and child_cleanup.get("lifecycle_pins") == 0
                and child_cleanup.get("lifecycle_lock_released") is True
                and child_cleanup.get("quarantined_workers") == []
                and child_cleanup.get("cleanup_failed_workers") == []
                and all(not members.get(group, [None]) for group in worker_groups)
                and not members.get(child.pid, [None])
            ) else "unknown",
            "gateway_process_group_gone": bool(members is not None and not members.get(child.pid)),
            "worker_process_groups_gone": bool(members is not None and all(
                not members.get(group) for group in worker_groups)),
            "gpu_compute_processes": gpu_processes,
            "lifecycle_pins": child_cleanup.get("lifecycle_pins"),
            "lifecycle_lock_released": child_cleanup.get("lifecycle_lock_released"),
            "quarantined_workers": child_cleanup.get("quarantined_workers"),
            "cleanup_failed_workers": child_cleanup.get("cleanup_failed_workers"),
        }

    def prepare():
        prepared = {"cache": static._prepare_cache()}
        static._check_gateway_imports()
        devices, prepared["environment"] = static._gpu_snapshot(
            timeout=min(10, max(0.1, deadline - time.monotonic() - 2 * FINAL_CHECKPOINT_RESERVE)))
        prepared["package_versions"] = {}
        for name in ("fastapi", "httpx", "pydantic", "uvicorn", "torch", "transformers", "vllm"):
            try:
                prepared["package_versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                prepared["package_versions"][name] = None
        prepared["observed_t4s"] = [
            {"cuda_ordinal": row["cuda_ordinal"], "gpu_uuid": row["uuid"], "name": row["name"]}
            for row in devices
        ]
        prepared["declared_models"] = {}
        from src.serving_config import load_config
        for layout in ("B", "D"):
            config_path = run_dir / f"{layout}.json"
            fd = os.open(config_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            _, digest = static.render_config(
                static.PROJECT_ROOT / f"configs/serving-{layout.lower()}.json",
                config_path, devices)
            os.chmod(config_path, 0o600)
            prepared[f"config_{layout}_sha256"] = digest
            config = load_config(config_path)
            prepared["declared_models"][layout] = {
                model.id: {"revision": model.revision} for model in config.models.values()
            }
        return prepared

    try:
        if scenario not in {"round-trip", "compensation"}:
            raise ValueError("Unknown live experiment scenario.")
        if not checkpoint():
            raise RuntimeError("initial_evidence_checkpoint_failed")
        preparation = Future()

        def run_preparation():
            try:
                preparation.set_result(prepare())
            except BaseException as error:
                preparation.set_exception(error)

        if deadline - time.monotonic() <= 2 * FINAL_CHECKPOINT_RESERVE:
            raise TimeoutError("remote_preparation_deadline_expired")
        Thread(target=run_preparation, daemon=True).start()
        try:
            summary.update(preparation.result(
                timeout=max(0, deadline - time.monotonic() - 2 * FINAL_CHECKPOINT_RESERVE)))
        except TimeoutError:
            raise TimeoutError("remote_preparation_deadline_expired") from None
        if not checkpoint():
            raise RuntimeError("prepared_evidence_checkpoint_failed")
        remaining = deadline - time.monotonic() - FINAL_CHECKPOINT_RESERVE
        child_budget = min(BUDGET - FINAL_CHECKPOINT_RESERVE, int(remaining))
        from src.live_placement_experiment import MINIMUM_BUDGET
        if child_budget < MINIMUM_BUDGET:
            raise TimeoutError("insufficient_child_budget_before_worker_start")
        child_output = run_dir / "local"
        child_command = [sys.executable, "-m", "src.live_placement_experiment",
            "--config-b", str(run_dir / "B.json"), "--config-d", str(run_dir / "D.json"),
            "--scenario", scenario, "--budget", str(child_budget), "--output", str(child_output)]
        child_log_path = run_dir / "child.log"
        fd = os.open(child_log_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        with child_log_path.open("wb") as child_log:
            child = subprocess.Popen(child_command, cwd=static.PROJECT_ROOT,
                                     start_new_session=True, close_fds=True,
                                     stdout=child_log, stderr=subprocess.STDOUT)
        summary["gateway_child"] = {"pid": child.pid, "pgid": child.pid, "command": "live_placement_experiment"}
        if not checkpoint():
            raise RuntimeError("child_started_checkpoint_failed")
        while child.poll() is None:
            remaining = deadline - time.monotonic() - FINAL_CHECKPOINT_RESERVE
            if remaining <= 0:
                raise TimeoutError("remote_experiment_deadline_expired")
            try:
                child.wait(timeout=min(CHECKPOINT_INTERVAL, remaining))
            except subprocess.TimeoutExpired:
                progress_file = child_output / "experiment.json"
                if progress_file.exists():
                    try:
                        progress = json.loads(progress_file.read_text(encoding="utf-8"))
                        summary["progress"] = {
                            "status": progress.get("status"),
                            "checks": progress.get("checks", {}),
                            "request_count": len(progress.get("request_rows", [])),
                            "event_count": len(progress.get("event_rows", [])),
                            "evidence_bounds": progress.get("evidence_bounds", {}),
                        }
                    except (OSError, ValueError, TypeError):
                        summary["progress"] = {"status": "unreadable"}
                if not checkpoint():
                    raise RuntimeError("periodic_evidence_checkpoint_failed")
        summary["gateway_child"]["exit_code"] = child.returncode
        observe_cleanup()
        if (child.returncode == 0 and summary.get("experiment", {}).get("status") == "pending"
                and summary["cleanup"]["status"] == "complete"):
            summary["status"] = "pending"
        checkpoint()
    except BaseException as error:
        summary["status"] = "incomplete"
        summary["failure"] = {"type": type(error).__name__,
                              "code": "timeout" if isinstance(error, TimeoutError) else "runner_failed"}
        if child is not None and child.poll() is None:
            summary["runner_requested_child_stop"] = True
            try:
                from src.vllm_engine import stop_process_group
                summary["child_stop"] = stop_process_group(child)
            except BaseException as stop_error:
                summary["child_stop_error"] = type(stop_error).__name__
            try:
                child.wait(timeout=min(15, max(0.1, deadline - time.monotonic())))
            except BaseException as wait_error:
                summary["child_wait_error"] = type(wait_error).__name__
        if child is not None and child.poll() is not None:
            try:
                summary["gateway_child"]["exit_code"] = child.returncode
                observe_cleanup()
            except BaseException as observation_error:
                summary["cleanup"] = {"status": "unknown", "error": type(observation_error).__name__}
        try:
            checkpoint()
        except BaseException as persist_error:
            summary["evidence_commit"] = "unknown"
            summary["evidence_commit_error"] = type(persist_error).__name__
    finally:
        if child is not None and child.poll() is None:
            try:
                from src.vllm_engine import stop_process_group
                summary["child_stop"] = stop_process_group(child)
                child.wait(timeout=15)
            except BaseException as error:
                summary.setdefault("cleanup", {})["status"] = "unknown"
                summary["child_stop_error"] = type(error).__name__
        try:
            if summary.get("evidence_commit") != "committed":
                checkpoint()
        except BaseException as error:
            summary["evidence_commit"] = "unknown"
            summary["evidence_commit_error"] = type(error).__name__
    return summary


def _required_checks_passed(summary):
    from src.live_placement_experiment import REQUIRED_CHECKS

    scenario = summary.get("scenario")
    required = REQUIRED_CHECKS.get(scenario)
    checks = summary.get("checks")
    return (required is not None and isinstance(checks, dict)
            and all(checks.get(name) is True for name in required))


@app.local_entrypoint()
def main(scenario: str = "round-trip", approved_cost: str = "", preflight: bool = False):
    if scenario not in {"round-trip", "compensation"}:
        raise ValueError("Select round-trip or compensation.")
    if preflight:
        from src.live_placement_experiment import preflight as validate_preflight
        from src.serving_config import load_config

        configs = {
            layout: load_config(static.ROOT / f"configs/serving-{layout.lower()}.json")
            for layout in ("B", "D")
        }
        _, _, packet = validate_preflight(configs, scenario, BUDGET)
        print(json.dumps({
            "scenario": scenario,
            "acceptance_id": packet["acceptance_id"],
            "source_bundle_sha256": static.source_bundle_hash(),
            "gpu": "T4:2", "cpu": 4, "memory_gib": 8,
            "remote_budget_seconds": BUDGET,
            "provider_timeout_seconds": PROVIDER_TIMEOUT,
            "automatic_retries": 0,
            "allocation_started": False,
            "preflight": packet,
        }, indent=2, sort_keys=True))
        return
    if not approved_cost.strip():
        raise ValueError("Select a scenario and supply --approved-cost after reviewing current rates and budget.")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=static.ROOT, text=True).strip()
    print(json.dumps({"commit": sha, "scenario": scenario, "gpu": "T4:2",
        "cpu": 4, "memory_gib": 8, "remote_budget_seconds": BUDGET,
        "provider_timeout_seconds": PROVIDER_TIMEOUT, "approved_cost": approved_cost,
        "evidence_volume": static.RESULT_VOLUME,
        "emergency_stop": "modal app stop <app-id printed at initialization>"}, indent=2))
    if input("Type RUN-LIVE to approve this exact allocation: ") != "RUN-LIVE":
        raise ValueError("Allocation not confirmed.")

    result = {"schema_version": 1, "acceptance_id": "live-db-t4-v2",
              "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-local-"
                  + uuid.uuid4().hex[:8], "scenario": scenario,
              "repository_sha": sha, "status": "incomplete", "checks": {},
              "provider_termination": {"status": "unknown"}, "evidence_commit": "unknown"}
    remote_error = None
    try:
        received = validate.remote(scenario, sha, static.source_bundle_hash())
        if (not isinstance(received, dict)
                or not isinstance(received.get("run_id"), str)
                or not re.fullmatch(r"[A-Za-z0-9-]+", received["run_id"])
                or not isinstance(received.get("checks"), dict)
                or not isinstance(received.get("cleanup"), dict)
                or not isinstance(received.get("provider_termination"), dict)):
            raise TypeError("Malformed live-placement result")
        result = received
    except BaseException as error:
        remote_error = error
        result["failure"] = {"type": type(error).__name__, "code": "remote_invocation_failed"}
    finally:
        previous_app = static.app
        static.app = app
        try:
            observed_stop = static._observe_provider_termination(
                time.monotonic() + LOCAL_PROVIDER_STOP)
            result["provider_termination"] = (
                observed_stop if isinstance(observed_stop, dict)
                else {"status": "unknown", "reason": "MalformedProviderObservation"})
        except BaseException as error:
            result["provider_termination"] = {"status": "unknown", "reason": type(error).__name__}
        finally:
            static.app = previous_app

    if (remote_error is None and result.get("status") == "pending"
            and result.get("evidence_commit") == "committed"
            and result.get("provider_termination", {}).get("status") == "confirmed"
            and result.get("cleanup", {}).get("status") == "complete"
            and _required_checks_passed(result)):
        result["status"] = "completed"
    else:
        result["status"] = "incomplete"
    try:
        static._write_local_final_summary(result, time.monotonic() + LOCAL_SUMMARY_RESERVE)
    except BaseException as error:
        result["status"] = "incomplete"
        result["local_summary_write_error"] = type(error).__name__
        raise
    print(json.dumps({"run_id": result["run_id"], "scenario": scenario,
                      "status": result["status"],
                      "evidence_commit": "committed" if result.get("evidence_commit") == "committed" else "unknown",
                      "cleanup": "complete" if result.get("cleanup", {}).get("status") == "complete" else "unknown",
                      "provider_termination": "confirmed" if result["provider_termination"].get("status") == "confirmed" else "unknown"},
                     sort_keys=True))
    if result["status"] != "completed":
        raise SystemExit(1)
