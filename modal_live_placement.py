"""Explicitly approved, bounded two-T4 live placement experiment."""

import json
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import modal

import modal_two_gpu_validation as static

app = modal.App("inference-live-placement")
BUDGET = 1568


@app.function(image=static.image, gpu="T4:2", cpu=4, memory=8192,
              max_containers=1, min_containers=0, scaledown_window=2,
              timeout=BUDGET + 60, retries=0,
              volumes={"/opt/huggingface": static.cache_volume,
                       "/opt/validation-runs": static.result_volume})
def validate(scenario: str, repository_sha: str, source_hash: str):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = static.RUN_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + BUDGET
    summary = {"schema_version": 1, "run_id": run_id, "mode": "live",
               "attempted_sequence": ["D", "B", "D"], "scenario": scenario, "status": "incomplete",
               "repository_sha": repository_sha, "source_bundle_sha256": source_hash,
               "checks": {}, "provider_termination": {"status": "unknown"}}
    try:
        summary["cache"] = static._prepare_cache()
        static._check_gateway_imports()
        devices, environment = static._gpu_snapshot()
        summary["environment"] = environment
        for layout in ("B", "D"):
            _, digest = static.render_config(
                static.PROJECT_ROOT / f"configs/serving-{layout.lower()}.json",
                run_dir / f"{layout}.json", devices)
            summary[f"config_{layout}_sha256"] = digest
        static._checkpoint(run_dir, summary, deadline)
        process = subprocess.Popen([sys.executable, "-m", "src.live_placement_experiment",
            "--config-b", str(run_dir / "B.json"), "--config-d", str(run_dir / "D.json"),
            "--scenario", scenario, "--budget", str(BUDGET),
            "--output", str(run_dir / "local")], cwd=static.PROJECT_ROOT,
            start_new_session=True)
        summary["child_pid"] = process.pid
        try:
            code = process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            static._record_failure(summary, TimeoutError("Live experiment envelope expired."))
            try:
                static._checkpoint(run_dir, summary, time.monotonic() + 2)
            finally:
                from src.vllm_engine import stop_process_group
                stop_process_group(process)
            raise
        payload = json.loads((run_dir / "local" / "experiment.json").read_text())
        summary["experiment"] = payload
        summary["checks"] = payload.get("checks", {})
        summary["cleanup"] = payload.get("cleanup", {"status": "unknown"})
        if code == 0 and payload.get("status") == "pending" and summary["cleanup"]["status"] == "complete":
            summary["status"] = "pending"
    except BaseException as error:
        static._record_failure(summary, error)
    finally:
        static._checkpoint(run_dir, summary, time.monotonic() + 10)
    return summary


@app.local_entrypoint()
def main(scenario: str = "round-trip", approved_cost: str = ""):
    if scenario not in {"round-trip", "compensation"} or not approved_cost.strip():
        raise ValueError("Select a scenario and supply --approved-cost after reviewing current rates and budget.")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=static.ROOT, text=True).strip()
    print(json.dumps({"commit": sha, "scenario": scenario, "gpu": "T4:2",
        "budget_seconds": BUDGET, "approved_cost": approved_cost,
        "evidence_volume": static.RESULT_VOLUME,
        "emergency_stop": "modal app stop <app-id printed at initialization>"}, indent=2))
    if input("Type RUN-LIVE to approve this exact allocation: ") != "RUN-LIVE":
        raise ValueError("Allocation not confirmed.")
    result = validate.remote(scenario, sha, static.source_bundle_hash())
    # Local finalization requires provider evidence from this app, not the static app.
    prior_app = static.app
    static.app = app
    try:
        result["provider_termination"] = static._observe_provider_termination(time.monotonic() + 58)
    finally:
        static.app = prior_app
    if (result.get("status") == "pending" and result.get("evidence_commit") == "committed"
            and result["provider_termination"].get("status") == "confirmed"
            and result.get("cleanup", {}).get("status") == "complete"
            and result.get("checks") and all(result["checks"].values())):
        result["status"] = "completed"
    static._write_local_final_summary(result, time.monotonic() + 5)
    print(json.dumps(result, indent=2))
    if result["status"] != "completed":
        raise SystemExit(1)
