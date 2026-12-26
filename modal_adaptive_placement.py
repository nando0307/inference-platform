"""Explicitly approved matched static-D/static-B/adaptive placement benchmark."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import modal

import modal_two_gpu_validation as static

app = modal.App("inference-adaptive-placement-benchmark")
ROOT = Path(__file__).parent
CACHE_VOLUME = modal.Volume.from_name("inference-huggingface-cache", version=2, create_if_missing=True)
RESULT_VOLUME_NAME = "inference-two-gpu-validation-evidence"
RESULT_VOLUME = modal.Volume.from_name(RESULT_VOLUME_NAME, create_if_missing=True)
REMOTE_BUDGET_SECONDS = 21_000
PROVIDER_TIMEOUT_SECONDS = 21_600
ARM_BUDGET_SECONDS = 2_160
RUN_ROOT = Path("/opt/validation-runs/adaptive-placement")
PROJECT_ROOT = Path("/root/inference-platform")
ORDER = (("static-d", 1), ("static-b", 1), ("adaptive", 1),
         ("static-b", 2), ("adaptive", 2), ("static-d", 2),
         ("adaptive", 3), ("static-d", 3), ("static-b", 3))


def _ensure_project_source_first(project_root=PROJECT_ROOT):
    """Prefer this checkout's bundled modules over same-named installed packages."""
    project_root = Path(project_root).resolve()
    if not project_root.is_dir():
        raise RuntimeError("project_source_unavailable")
    source_path = str(project_root)
    sys.path[:] = [entry for entry in sys.path if entry != source_path]
    sys.path.insert(0, source_path)


def _gpu_compute_processes():
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True)
        processes = []
        for row in csv.reader(completed.stdout.splitlines()):
            if len(row) != 2 or int(row[0].strip()) <= 0 or not row[1].strip():
                raise ValueError("invalid GPU process row")
            processes.append({"pid": int(row[0].strip()), "gpu_uuid": row[1].strip()})
        return {"status": "available", "processes": processes}
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error) as error:
        return {"status": "unavailable", "processes": None, "error_code": type(error).__name__}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _private_json(path, value):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        temporary.unlink(missing_ok=True)


@app.function(image=static.image, cpu=1, memory=2048, timeout=300, retries=0,
              volumes={"/opt/huggingface": CACHE_VOLUME})
def verify_offline_cache():
    _ensure_project_source_first()
    from benchmarks.workload_generator.prompts import load_tokenizers

    cache = static._prepare_cache()
    tokenizers = load_tokenizers()
    return {"cache": cache, "tokenizer_models": sorted(tokenizers)}


@app.function(image=static.image, gpu="T4:2", cpu=4, memory=8192,
              max_containers=1, min_containers=0, scaledown_window=2,
              timeout=PROVIDER_TIMEOUT_SECONDS, retries=0,
              volumes={"/opt/huggingface": CACHE_VOLUME,
                       "/opt/validation-runs": RESULT_VOLUME})
def run_comparison(source_commit, source_bundle_sha256):
    _ensure_project_source_first()
    from benchmarks.workload_generator.config import load_scenario
    from benchmarks.workload_generator.prompts import PromptProvider, load_tokenizers
    from benchmarks.workload_generator.trace import generate_trace, metadata, write_trace
    from benchmarks.workload_generator.placement_compare import compare_runs
    from modal_hf_cache import MODELS as PINNED_REVISIONS

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = RUN_ROOT / run_id
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(run_dir, 0o700)
    deadline = time.monotonic() + REMOTE_BUDGET_SECONDS
    summary = {"schema_version": 1, "run_id": run_id, "status": "incomplete",
               "source_commit": source_commit, "source_bundle_sha256": source_bundle_sha256,
               "scenario": "adaptive_db_15min", "sequence": [], "hardware": None,
               "evidence_commit": "pending", "comparison": None}
    _private_json(run_dir / "summary-v1.json", summary)

    def checkpoint():
        summary["evidence_commit"] = "pending"
        _atomic_json(run_dir / "summary-v1.json", summary)
        try:
            RESULT_VOLUME.commit()
            summary["evidence_commit"] = "committed"
            _atomic_json(run_dir / "summary-v1.json", summary)
            RESULT_VOLUME.commit()
        except BaseException:
            summary["evidence_commit"] = "failed"
            _atomic_json(run_dir / "summary-v1.json", summary)
            raise

    try:
        cache = static._prepare_cache()
        devices, environment = static._gpu_snapshot(timeout=20)
        if len(devices) != 2 or any(row.get("name") not in {"Tesla T4", "NVIDIA T4"} for row in devices):
            raise RuntimeError("hardware_mismatch")
        summary["hardware"] = {"kind": "two-t4", "devices": devices, "runtime": environment}
        config_d, digest_d = static.render_config(
            PROJECT_ROOT / "configs/serving-d.json", run_dir / "serving-d.json", devices)
        config_b, digest_b = static.render_config(
            PROJECT_ROOT / "configs/serving-b.json", run_dir / "serving-b.json", devices)
        (run_dir / "serving-d.json").chmod(0o600)
        (run_dir / "serving-b.json").chmod(0o600)
        if config_d.policy != "least-inflight" or config_b.policy != "least-inflight":
            raise RuntimeError("routing_policy_mismatch")
        scenario = load_scenario(PROJECT_ROOT / "configs/workloads/adaptive_db_15min.json")
        records = generate_trace(scenario, prompt_provider=PromptProvider(
            corpus_id=scenario.prompt_corpus_id, tokenizers=load_tokenizers()))
        trace_path = run_dir / "trace.jsonl"
        trace_meta = metadata(scenario, records)
        if {key: value.get("revision") for key, value in trace_meta["models"].items()} != PINNED_REVISIONS:
            raise RuntimeError("trace_revisions_do_not_match_offline_cache_manifest")
        write_trace(records, trace_meta, trace_path)
        runtime_manifest = {
            "hardware": summary["hardware"], "runtime_versions": environment,
            "declared_model_revisions": trace_meta["models"], "cache": cache,
            "source_bundle_sha256": source_bundle_sha256,
            "config_d_sha256": digest_d, "config_b_sha256": digest_b,
        }
        manifest_path = run_dir / "runtime-manifest.json"
        _private_json(manifest_path, runtime_manifest)
        summary["trace"] = {"path": trace_path.name, "trace_sha256": _sha(trace_path.read_bytes()),
                             "metadata_sha256": _sha(trace_path.with_suffix(".meta.json").read_bytes())}
        summary["config_d_sha256"], summary["config_b_sha256"] = digest_d, digest_b
        for policy, block in ORDER:
            if time.monotonic() + ARM_BUDGET_SECONDS > deadline:
                summary["incomplete_reason"] = "insufficient_remote_budget_for_next_arm"
                break
            arm_dir = run_dir / f"{policy}-{block}"
            command = [sys.executable, "-m", "benchmarks.adaptive_placement_runner",
                       "--trace", str(trace_path), "--config-d", str(run_dir / "serving-d.json"),
                       "--config-b", str(run_dir / "serving-b.json"), "--policy", policy,
                       "--block", str(block), "--output", str(arm_dir),
                       "--source-commit", source_commit, "--runtime-manifest", str(manifest_path)]
            arm = {"policy": policy, "block": block, "status": "running",
                   "started_at": datetime.now(timezone.utc).isoformat()}
            try:
                completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False,
                                           capture_output=True, text=True,
                                           timeout=ARM_BUDGET_SECONDS,
                                           env={**os.environ, "ROUTING_BACKEND": "python",
                                                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
                run_meta_path = arm_dir / "results.run.json"
                arm_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {}
                arm.update({"exit_code": completed.returncode,
                            "status": "complete" if completed.returncode == 0 and arm_meta.get("complete") is True else "incomplete",
                            "result_file": str(arm_dir / "results.jsonl"),
                            "cleanup": arm_meta.get("cleanup"),
                            "adaptive_exercised": arm_meta.get("adaptive_exercised")})
                if arm["status"] != "complete" or arm_meta.get("cleanup_proven") is not True:
                    summary["incomplete_reason"] = "arm_or_cleanup_incomplete"
            except subprocess.TimeoutExpired:
                arm.update(status="incomplete", error_code="arm_deadline_exceeded")
                summary["incomplete_reason"] = "arm_deadline_exceeded"
            arm["gpu_cleanup_observation"] = _gpu_compute_processes()
            if arm["gpu_cleanup_observation"]["status"] != "available" or arm["gpu_cleanup_observation"]["processes"]:
                arm["status"] = "incomplete"
                summary["incomplete_reason"] = "gpu_cleanup_unproven"
            arm["finished_at"] = datetime.now(timezone.utc).isoformat()
            summary["sequence"].append(arm)
            checkpoint()
            if arm["status"] != "complete":
                break
        if len(summary["sequence"]) == len(ORDER) and all(row["status"] == "complete" for row in summary["sequence"]):
            groups = {policy: [run_dir / f"{policy}-{block}" / "results.jsonl" for block in (1, 2, 3)]
                      for policy in ("static-d", "static-b", "adaptive")}
            comparison = compare_runs(groups, {**trace_meta, "records": records,
                                                "trace_sha256": summary["trace"]["trace_sha256"],
                                                "trace_metadata_sha256": summary["trace"]["metadata_sha256"]})
            _private_json(run_dir / "placement-comparison.json", comparison)
            summary["comparison"] = {"path": "placement-comparison.json",
                                     "eligible": comparison["comparison_eligible"],
                                     "reasons": comparison["eligibility_reasons"]}
            summary["status"] = "completed" if comparison["comparison_eligible"] else "incomplete"
            if summary["status"] != "completed":
                summary["incomplete_reason"] = "matched_comparison_ineligible"
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        checkpoint()
        return {"run_id": run_id, "status": summary["status"],
                "volume": RESULT_VOLUME_NAME, "path": f"adaptive-placement/{run_id}",
                "arms_completed": sum(row["status"] == "complete" for row in summary["sequence"]),
                "comparison": summary["comparison"]}
    except BaseException as error:
        summary["status"] = "incomplete"
        summary["error_code"] = type(error).__name__
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            checkpoint()
        except Exception:
            pass
        raise


@app.local_entrypoint()
def main(preflight: bool = False, approved_cost: str = ""):
    if preflight:
        from benchmarks.workload_generator.config import load_scenario
        from src.serving_config import load_config
        scenario = load_scenario(ROOT / "configs/workloads/adaptive_db_15min.json")
        d = load_config(ROOT / "configs/serving-d.json")
        b = load_config(ROOT / "configs/serving-b.json")
        from src.live_placement_adapter import catalog_config

        catalog_d, workers_d = catalog_config({"D": d, "B": b}, "D")
        catalog_b, workers_b = catalog_config({"D": d, "B": b}, "B")
        if (scenario.duration_s != 900 or d.policy != "least-inflight" or b.policy != "least-inflight"
                or d.placement != "D" or b.placement != "B"
                or workers_d != frozenset({"small-0", "large-0"})
                or workers_b != frozenset({"small-0", "large-0", "small-1"})
                or catalog_d.models != catalog_b.models):
            raise SystemExit("Preflight refused incompatible scenario or serving layouts.")
        cache = verify_offline_cache.remote()
        print(json.dumps({"preflight": "passed", "allocation_started": False,
                          "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                          "scenario": scenario.id, "duration_seconds": 900,
                          "gpu": "T4:2", "cpu": 4, "memory_gib": 8,
                          "remote_budget_seconds": REMOTE_BUDGET_SECONDS,
                          "provider_timeout_seconds": PROVIDER_TIMEOUT_SECONDS,
                          "offline_cache": cache}, sort_keys=True))
        return
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if status.strip():
        raise SystemExit("Refusing to allocate GPU resources from a dirty source tree.")
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_hash = static.source_bundle_hash(ROOT)
    print("This run allocates two T4 GPUs, 4 CPU, and 8 GiB RAM for up to six hours.")
    print("It performs nine matched 15-minute arms plus startup, warmups, and cleanup.")
    print("Review the current Modal workspace budget and regional price estimate.")
    if not approved_cost.strip():
        approved_cost = input("Enter the reviewed cost estimate: ").strip()
    if not approved_cost.strip():
        raise SystemExit("A reviewed exact cost estimate is required.")
    approval = input("Type RUN-ADAPTIVE-DB to approve this exact allocation: ").strip()
    if approval != "RUN-ADAPTIVE-DB":
        raise SystemExit("Adaptive comparison not started.")
    result = run_comparison.remote(source_commit, source_hash)
    print(json.dumps({"approved_cost": approved_cost, **result}, indent=2, sort_keys=True))
