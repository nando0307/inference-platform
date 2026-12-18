"""Approval-gated, one-placement validation on two T4 GPUs in one Modal container."""

from collections import deque
import asyncio
import io
import hashlib
import json
import os
import re
import secrets
import select
import shlex
import signal
import socket
import subprocess
import sys
import time
import threading
import tempfile
import uuid
import urllib.request
from urllib.parse import urlsplit
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).parent
PROJECT_ROOT = Path("/root/inference-platform")
IMAGE_DIGEST = "vllm/vllm-openai@sha256:91ee972ab751fb7180bc71c175865e36b091686600dca783d52b2511399810b3"
PYTHON_ALIAS_SETUP = 'RUN ln -s "$(command -v python3)" "$(dirname "$(command -v python3)")/python"'
APP_BUDGET_SECONDS = 900
PROVIDER_TIMEOUT_SECONDS = 958
STARTUP_LIMIT_SECONDS = 360
FINAL_SUMMARY_RESERVE_SECONDS = 5
CLEANUP_RESERVE_SECONDS = 58
LOG_TAIL_BYTES = 16_384
UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]{36}$")
RESULT_VOLUME = "inference-two-gpu-validation-evidence"
RUN_ROOT = Path(os.environ.get("TWO_GPU_RUN_ROOT", "/opt/validation-runs"))

app = modal.App("inference-two-gpu-validation")
cache_volume = modal.Volume.from_name("inference-huggingface-cache", version=2, create_if_missing=True)
result_volume = modal.Volume.from_name(RESULT_VOLUME, create_if_missing=True)

SOURCE_EXCLUDES = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
                   ".ruff_cache", "build", "build-env", "dist", "target", "node_modules",
                   ".ua", ".lavish", "benchmark-results", "models", "two-gpu-validation-results",
                   "capacity-calibration-results"}


def _ignore_source_path(path, root=ROOT):
    root = Path(root)
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    return (bool(SOURCE_EXCLUDES.intersection(relative.parts))
            or any(part.startswith(".env") and part != ".env.example" for part in relative.parts)
            or relative.name == ".DS_Store"
            or ("logs" in relative.parts and relative.suffix != ".md")
            or relative.suffix in {".pyc", ".bin", ".safetensors", ".gguf"})


def source_bundle_hash(root=ROOT):
    root = Path(root)
    digest = hashlib.sha256()
    files = (path for path in root.rglob("*")
             if path.is_file() and not _ignore_source_path(path, root))
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix().encode()
        payload = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


image = (
    modal.Image.from_registry(IMAGE_DIGEST, setup_dockerfile_commands=[PYTHON_ALIAS_SETUP])
    .entrypoint([])
    .env({
        "HF_HOME": "/opt/huggingface",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_NO_USAGE_STATS": "1",
        "ROUTING_BACKEND": "python",
    })
    .env({"PYTHONPATH": "/root/inference-platform"})
    .add_local_dir(ROOT, "/root/inference-platform", copy=True,
                   ignore=lambda path: _ignore_source_path(path, ROOT))
    .add_local_python_source("benchmarks", copy=True)
    .add_local_python_source("modal_hf_cache")
)


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def render_config(template_path, output_path, devices):
    """Render one checked-in A-D template using observed UUIDs and validate it."""
    from src.serving_config import load_config

    if len(devices) != 2 or any(not UUID_RE.fullmatch(row.get("uuid", "")) for row in devices):
        raise ValueError("Exactly two observed GPU UUIDs are required.")
    if devices[0]["uuid"] == devices[1]["uuid"]:
        raise ValueError("Observed GPU UUIDs must be distinct.")
    raw = json.loads(Path(template_path).read_text(encoding="utf-8"))
    host_id = next(iter(raw["hosts"]))
    raw["hosts"][host_id]["gpu_uuids"] = [row["uuid"] for row in devices]
    for worker in raw["workers"]:
        worker["gpu_uuid"] = devices[worker["cuda_device"]]["uuid"]
    rendered = json.dumps(raw, indent=2) + "\n"
    Path(output_path).write_text(rendered, encoding="utf-8")
    config = load_config(output_path)
    if len(config.workers) not in (2, 3):
        raise ValueError("Unexpected worker membership in rendered placement.")
    return config, _sha256(rendered.encode())


def validate_devices(rows):
    """Require exactly two distinct T4s and return stable CUDA ordinal evidence."""
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("Exactly two visible GPU devices are required.")
    devices = []
    for ordinal, row in enumerate(rows):
        if row.get("name") != "Tesla T4" and row.get("name") != "NVIDIA T4":
            raise ValueError(f"CUDA device {ordinal} is not a T4.")
        device_uuid = row.get("uuid")
        if not isinstance(device_uuid, str) or not UUID_RE.fullmatch(device_uuid):
            raise ValueError(f"CUDA device {ordinal} has no verifiable physical UUID.")
        devices.append({"cuda_ordinal": ordinal, "uuid": device_uuid, "name": row["name"],
                        "memory_total_bytes": row.get("memory_total_bytes")})
    if len({device["uuid"] for device in devices}) != 2:
        raise ValueError("CUDA devices do not map to two distinct physical UUIDs.")
    return devices


def _normalize_gpu_uuid(value):
    if isinstance(value, str) and UUID_RE.fullmatch(value):
        return value
    if isinstance(value, uuid.UUID):
        return f"GPU-{value}"
    if isinstance(value, bytes) and len(value) == 16:
        return f"GPU-{uuid.UUID(bytes=value)}"
    return None


def _map_cuda_uuid_order(nvidia_devices, torch_uuids, visible_devices):
    """Map CUDA ordinals to physical UUIDs using the strongest available evidence."""
    by_uuid = {row["uuid"]: row for row in nvidia_devices}
    by_index = {row["index"]: row["uuid"] for row in nvidia_devices}
    normalized = [_normalize_gpu_uuid(value) for value in torch_uuids]
    if len(normalized) == 2 and all(normalized):
        if len(set(normalized)) != 2 or any(value not in by_uuid for value in normalized):
            raise RuntimeError("PyTorch GPU UUIDs do not match the nvidia-smi device inventory.")

    tokens = [value.strip() for value in (visible_devices or "").split(",") if value.strip()]
    if tokens:
        if len(tokens) != 2:
            raise RuntimeError("CUDA_VISIBLE_DEVICES does not identify exactly two GPUs.")
        if all(UUID_RE.fullmatch(value) for value in tokens):
            mapped = tokens
            source = "CUDA_VISIBLE_DEVICES_UUIDs"
        elif all(value.isdecimal() for value in tokens):
            try:
                mapped = [by_index[int(value)] for value in tokens]
            except KeyError as error:
                raise RuntimeError("CUDA_VISIBLE_DEVICES index is absent from nvidia-smi inventory.") from error
            source = "CUDA_VISIBLE_DEVICES_indices"
        else:
            raise RuntimeError("CUDA_VISIBLE_DEVICES has an unsupported GPU identifier format.")
    else:
        if len(normalized) == 2 and all(normalized):
            return normalized, "torch_device_properties"
        if len(nvidia_devices) != 2:
            raise RuntimeError("Cannot map CUDA ordinals without a two-device visible inventory.")
        mapped = [row["uuid"] for row in sorted(nvidia_devices, key=lambda row: row["index"])]
        source = "nvidia_smi_visible_order"
    if len(set(mapped)) != 2 or any(value not in by_uuid for value in mapped):
        raise RuntimeError("CUDA ordinal mapping does not match two distinct nvidia-smi GPU UUIDs.")
    if len(normalized) == 2 and any(
            value is not None and value != mapped[ordinal]
            for ordinal, value in enumerate(normalized)):
        raise RuntimeError("Partial PyTorch GPU UUID evidence conflicts with the selected mapping.")
    return mapped, source


def _gpu_snapshot(timeout=10):
    import torch
    from importlib.metadata import version

    if version("vllm") != "0.33.0":
        raise RuntimeError("Pinned vLLM 0.33.0 is required.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("The Modal allocation must expose exactly two CUDA devices.")
    nvidia = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,driver_version",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=timeout,
    )
    nvidia_rows = []
    for line in nvidia.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7:
            raise RuntimeError("nvidia-smi returned an unparseable GPU inventory row.")
        try:
            index = int(fields[0])
        except ValueError as error:
            raise RuntimeError("nvidia-smi returned a nonnumeric GPU index.") from error
        nvidia_rows.append({"index": index, "uuid": fields[1], "name": fields[2],
                            "telemetry": fields[1:]})
    if len(nvidia_rows) != 2 or any(not UUID_RE.fullmatch(row["uuid"]) for row in nvidia_rows):
        raise RuntimeError("nvidia-smi did not report exactly two GPUs with physical UUIDs.")
    properties = [torch.cuda.get_device_properties(ordinal) for ordinal in range(2)]
    mapped_uuids, mapping_source = _map_cuda_uuid_order(
        nvidia_rows, [getattr(row, "uuid", None) for row in properties],
        os.environ.get("CUDA_VISIBLE_DEVICES"))
    devices = validate_devices([
        {"name": props.name, "uuid": mapped_uuids[ordinal],
         "memory_total_bytes": props.total_memory}
        for ordinal, props in enumerate(properties)])
    by_uuid = {row["uuid"]: row for row in nvidia_rows}
    if any(by_uuid[row["uuid"]]["name"] not in {"Tesla T4", "NVIDIA T4"} for row in devices):
        raise ValueError("nvidia-smi reports a non-T4 device in the CUDA ordinal mapping.")
    telemetry = "\n".join(", ".join(by_uuid[row["uuid"]]["telemetry"]) for row in devices)
    return devices, {"python": sys.version, "torch": version("torch"), "vllm": version("vllm"),
                     "cuda_runtime": torch.version.cuda, "nvidia_smi": telemetry,
                     "gpu_uuid_mapping_source": mapping_source,
                     "image": IMAGE_DIGEST, "router_backend": "python"}


def _sanitize_log(data):
    text = data.decode("utf-8", errors="replace")
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)(token|secret|password|api[-_]?key)([=: ]+)[^\s,;]+",
                  r"\1\2[REDACTED]", text)
    text = re.sub(r"(?i)(--?(?:api[-_]key|token|secret|password)(?:=|\s+))\S+",
                  r"\1[REDACTED]", text)
    return text[-LOG_TAIL_BYTES:].encode("utf-8", errors="replace")


def _drain_output(pipe, path, *, echo=False):
    tail = deque()
    size = 0
    with open(path, "wb") as saved:
        while True:
            chunk = pipe.read1(4096)
            if not chunk:
                break
            tail.append(chunk)
            size += len(chunk)
            while size > LOG_TAIL_BYTES and tail:
                extra = size - LOG_TAIL_BYTES
                first = tail.popleft()
                if len(first) > extra:
                    tail.appendleft(first[extra:])
                    size -= extra
                else:
                    size -= len(first)
            encoded = _sanitize_log(b"".join(tail))
            saved.seek(0)
            saved.write(encoded)
            saved.truncate()
            saved.flush()
            if echo:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
    pipe.close()


def _tail(path):
    try:
        return _sanitize_log(Path(path).read_bytes()).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _checkpoint(run_dir, summary, deadline=None):
    path = Path(run_dir) / "summary-v1.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    remaining = float("inf") if deadline is None else deadline - time.monotonic()
    commit_async = getattr(result_volume.commit, "aio", None)
    if remaining <= 0 or commit_async is None:
        summary["evidence_commit"] = "unknown"
        if summary.get("status") == "completed":
            summary["status"] = "failed"
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path
    summary["evidence_commit"] = "attempted"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        async def commit():
            await asyncio.wait_for(commit_async(), timeout=remaining)
        asyncio.run(commit())
        summary["evidence_commit"] = "committed"
    except Exception as error:
        summary["evidence_commit"] = "unknown"
        summary["evidence_commit_error"] = type(error).__name__
    if summary.get("status") == "completed" and summary.get("evidence_commit") != "committed":
        summary["status"] = "failed"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _record_failure(summary, error):
    summary["status"] = "failed" if summary.get("cases") else "incomplete"
    summary["error"] = {"type": type(error).__name__, "message": str(error)[:1000]}
    return summary


def _cleanup_complete(cleanup):
    members = cleanup.get("worker_pgid_members_after")
    return (cleanup.get("status") == "complete"
            and cleanup.get("worker_ownership_complete") is True
            and not cleanup.get("owned_compute_pids_remaining")
            and all(cleanup.get(name) is None
                    or cleanup.get(name, {}).get("gone") is True
                    for name in ("protocol", "gateway"))
            and all(row.get("gone") is True
                    for row in cleanup.get("worker_process_groups", {}).values())
            and isinstance(members, dict)
            and all(not pids for pids in members.values()))


def _ensure_before_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("The 900-second application deadline expired.")


def _deadline_sleep(seconds, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("The 900-second application deadline expired.")
    time.sleep(min(seconds, remaining))


def _process_group_gone(pgid):
    try:
        os.killpg(pgid, 0)
        return False
    except ProcessLookupError:
        return True


def _stop_process_group_id(pgid, *, terminate_seconds=10, kill_seconds=5):
    evidence = {"pgid": pgid, "term_sent": False, "kill_sent": False, "gone": False}
    for sig, seconds in ((signal.SIGTERM, terminate_seconds), (signal.SIGKILL, kill_seconds)):
        try:
            if _process_group_gone(pgid):
                break
            os.killpg(pgid, sig)
            evidence["term_sent" if sig == signal.SIGTERM else "kill_sent"] = True
        except ProcessLookupError:
            break
        except OSError as error:
            evidence["error"] = type(error).__name__
            break
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            try:
                if _process_group_gone(pgid):
                    break
            except OSError as error:
                evidence["error"] = type(error).__name__
                break
            time.sleep(0.05)
    try:
        evidence["gone"] = _process_group_gone(pgid)
    except OSError as error:
        evidence["error"] = type(error).__name__
    return evidence


def _stop_group(process):
    evidence = {"pid": process.pid, **_stop_process_group_id(process.pid)}
    process.poll()
    evidence["returncode"] = process.returncode
    return evidence


def _signal_verified_worker(worker, sig):
    if worker.get("ownership_status") not in {"observed", "verified"}:
        raise RuntimeError("Worker process-group ownership is not verified.")
    pgid = worker.get("pgid")
    if type(pgid) is not int or pgid <= 0:
        raise RuntimeError("Worker process group is unavailable.")
    live_rows = _process_table(timeout=2)
    members = {(row.get("pid"), row.get("pgid"), row.get("start_ticks"))
               for row in live_rows
               if type(row.get("pid")) is int and row["pid"] > 0
               and type(row.get("pgid")) is int
               and type(row.get("start_ticks")) is int and row["start_ticks"] > 0}
    if not any(type(item.get("pid")) is int and item["pid"] > 0
               and item.get("pgid") == pgid
               and type(item.get("start_ticks")) is int and item["start_ticks"] > 0
               and (item["pid"], pgid, item["start_ticks"]) in members
               and _process_start_ticks(item["pid"]) == item["start_ticks"]
               for item in worker.get("owned_members", [])):
        raise RuntimeError("No live verified worker-group member remains.")
    os.killpg(pgid, sig)


def _wait_protocol_after_control_eof(protocol, deadline, *, gateway_stop_acknowledged):
    if not gateway_stop_acknowledged:
        raise RuntimeError("Protocol runner-control channel closed unexpectedly.")
    remaining = deadline - time.monotonic() - CLEANUP_RESERVE_SECONDS
    if remaining <= 0:
        raise TimeoutError("Application deadline expired while protocol exited.")
    try:
        return protocol.wait(timeout=min(30, remaining))
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Protocol did not finish after confirmed gateway shutdown.") from error


def _handle_protocol_action(request, failure_worker, worker_processes, gateway, deadline):
    if not isinstance(request, dict) or set(request) != {"action"}:
        raise ValueError("Malformed protocol control request.")
    if request["action"] == "stop_failure_worker":
        _signal_verified_worker(worker_processes[failure_worker], signal.SIGTERM)
        return {"ok": True}
    if request["action"] == "stop_gateway":
        if gateway is None:
            raise RuntimeError("No runner-owned gateway is available.")
        remaining = deadline - time.monotonic() - CLEANUP_RESERVE_SECONDS
        if remaining <= 0:
            raise TimeoutError("Application deadline expired during gateway shutdown.")
        gateway.send_signal(signal.SIGTERM)
        return {"ok": True, "exit_status": gateway.wait(timeout=min(35, remaining))}
    raise ValueError("Unknown protocol control action.")


def _cleanup_owned_groups(protocol, gateway, worker_processes, *, deadline):
    """Use one bounded reserve for client, gateway, and all engine process groups."""
    targets = {}
    if protocol is not None:
        targets["protocol"] = protocol.pid
    if gateway is not None:
        targets["gateway"] = gateway.pid
    for worker_id, row in worker_processes.items():
        pgid = row.get("pgid")
        if type(pgid) is int and pgid > 0:
            targets[f"worker:{worker_id}"] = pgid
    records = {name: {"pgid": pgid, "term_sent": False, "kill_sent": False,
                      "gone": False} for name, pgid in targets.items()}
    started = time.monotonic()
    direct_children = {name: process for name, process in
                       (("protocol", protocol), ("gateway", gateway)) if process is not None}

    def state(name):
        process = direct_children.get(name)
        if process is not None:
            process.poll()
        try:
            return _process_group_gone(targets[name])
        except OSError as error:
            records[name]["error"] = type(error).__name__
            return False

    def signal_group(name, sig):
        if state(name):
            records[name]["gone"] = True
            return
        try:
            if name.startswith("worker:"):
                worker_id = name.split(":", 1)[1]
                _signal_verified_worker(worker_processes[worker_id], sig)
            else:
                os.killpg(targets[name], sig)
            records[name]["term_sent" if sig == signal.SIGTERM else "kill_sent"] = True
        except ProcessLookupError:
            records[name]["gone"] = True
        except RuntimeError as error:
            records[name]["ownership_status"] = "unknown"
            records[name]["error"] = type(error).__name__
        except OSError as error:
            records[name]["error"] = type(error).__name__

    def wait(names, seconds):
        until = min(deadline - 3, time.monotonic() + seconds)
        while time.monotonic() < until:
            pending = []
            for name in names:
                records[name]["gone"] = state(name)
                if not records[name]["gone"]:
                    pending.append(name)
            if not pending:
                return
            time.sleep(0.1)

    runner_groups = [name for name in ("protocol", "gateway") if name in targets]
    for name in runner_groups:
        signal_group(name, signal.SIGTERM)
    wait(runner_groups, 12)
    worker_groups = [name for name in targets if name.startswith("worker:")]
    for name in worker_groups:
        if not state(name):
            signal_group(name, signal.SIGTERM)
    wait(worker_groups, 20)
    for name in targets:
        if not state(name):
            signal_group(name, signal.SIGKILL)
    wait(list(targets), 20)
    for name in targets:
        records[name]["gone"] = state(name)
    for name, process in (("protocol", protocol), ("gateway", gateway)):
        if process is not None:
            try:
                process.poll()
                records[name]["returncode"] = process.returncode
            except Exception as error:
                records[name]["poll_error"] = type(error).__name__
    records["elapsed_seconds"] = round(time.monotonic() - started, 3)
    worker_records = {
        worker_id: records.get(f"worker:{worker_id}",
            {"pgid": row.get("pgid"), "gone": False, "ownership_status": "unknown"})
        for worker_id, row in worker_processes.items()
    }
    ownership_complete = all(row.get("ownership_status") in {"observed", "verified"}
                             and type(row.get("pgid")) is int for row in worker_processes.values())
    return {"protocol": records.get("protocol"), "gateway": records.get("gateway"),
            "worker_process_groups": worker_records,
            "worker_ownership_complete": ownership_complete,
            "elapsed_seconds": records["elapsed_seconds"]}


def _prepare_cache():
    from modal_hf_cache import HF_HOME, MANIFEST, MODELS, snapshot_path, verify_snapshot

    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError("Verified model cache is missing; this runner never downloads weights.") from error
    checks = {}
    for repo, revision in MODELS.items():
        entry = manifest.get(repo)
        if not isinstance(entry, dict) or entry.get("revision") != revision:
            raise RuntimeError(f"Verified cache manifest does not match pinned revision for {repo}.")
        verify_snapshot(snapshot_path(HF_HOME, repo, revision), HF_HOME, entry["paths"])
        checks[repo] = {"revision": revision, "available": True}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return checks


def _check_gateway_imports():
    """Fail early if the pinned vLLM image cannot import the project's gateway stack."""
    from importlib.metadata import version
    import fastapi
    import httpx
    import uvicorn
    import pydantic

    return {"fastapi": fastapi.__version__, "httpx": httpx.__version__,
            "uvicorn": uvicorn.__version__, "pydantic": pydantic.__version__,
            "vllm": version("vllm")}


def _gpu_processes(timeout=10):
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=timeout,
    )
    rows = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", 2)]
        if len(fields) == 3:
            rows.append({"pid": int(fields[0]), "gpu_uuid": fields[1], "process_name": fields[2]})
    return rows


def _process_start_ticks(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _process_table(timeout=10):
    output = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,command="], check=True,
                            capture_output=True, text=True, timeout=timeout).stdout
    rows = []
    for line in output.splitlines():
        try:
            pid, ppid, pgid, command = line.strip().split(None, 3)
            rows.append({"pid": int(pid), "ppid": int(ppid), "pgid": int(pgid),
                         "start_ticks": _process_start_ticks(int(pid)), "command": command})
        except (ValueError, TypeError):
            continue
    return rows


def _is_gateway_descendant(row, process_rows, gateway_pid):
    by_pid = {item["pid"]: item for item in process_rows}
    current = row
    visited = set()
    while current and current["pid"] not in visited:
        if current["pid"] == gateway_pid:
            return True
        visited.add(current["pid"])
        current = by_pid.get(current.get("ppid"))
    return False


def _has_exact_port(command, port):
    try:
        args = shlex.split(command)
    except ValueError:
        return False
    return any(args[index] == "--port" and args[index + 1] == str(port)
               for index in range(len(args) - 1))


def _process_groups(timeout=10):
    return {row["pid"]: row["pgid"] for row in _process_table(timeout)}


def _worker_process_evidence(worker_id, pgid, expected_uuid, process_rows, gpu_processes):
    by_parent = {}
    for row in process_rows:
        by_parent.setdefault(row["ppid"], []).append(row)
    members = []
    pending = [next((row for row in process_rows if row["pid"] == pgid), None)]
    if pending[0] is None:
        raise RuntimeError(f"Worker {worker_id} process command is unverifiable.")
    while pending:
        row = pending.pop()
        if row["pgid"] != pgid:
            continue
        members.append(row)
        pending.extend(by_parent.get(row["pid"], ()))
    gpu_by_pid = {row["pid"]: row["gpu_uuid"] for row in gpu_processes}
    if any(gpu_by_pid.get(row["pid"], expected_uuid) != expected_uuid for row in members):
        raise RuntimeError(f"Worker {worker_id} descendant uses an unexpected GPU UUID.")
    return [{"pid": row["pid"], "ppid": row["ppid"], "pgid": row["pgid"],
             "command": re.sub(r"(?i)(--?(?:api[-_]key|token|secret|password)(?:=|\s+))\S+",
                                r"\1[REDACTED]", row["command"])[:2048],
             "gpu_uuid": gpu_by_pid.get(row["pid"]), "expected_gpu_uuid": expected_uuid,
             "gpu_compute_process": row["pid"] in gpu_by_pid} for row in sorted(members, key=lambda item: item["pid"])]


def _gateway_metrics(token, timeout=5, path="/metrics"):
    request = urllib.request.Request(
        f"http://127.0.0.1:8000{path}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _has_device_telemetry(sample):
    if sample.get("status") == "unknown":
        return False
    rows = [line.split(",") for line in sample.get("nvidia_smi", "").splitlines()]
    if len(rows) != 2 or any(len(row) != 6 for row in rows):
        return False
    try:
        return (len({row[0].strip() for row in rows}) == 2
                and all(UUID_RE.fullmatch(row[0].strip()) for row in rows)
                and all(float(row[index].strip()) >= 0 for row in rows for index in (2, 3, 4)))
    except ValueError:
        return False


def _confirmed_active_workers(before, after):
    return sorted(worker_id for worker_id, row in before.get("workers", {}).items()
                  if (sum(after.get("worker_requests", {}).get(worker_id, {}).values())
                      > sum(before.get("worker_requests", {}).get(worker_id, {}).values())
                      or row.get("in_flight", 0) > 0
                      and after.get("workers", {}).get(worker_id, {}).get("in_flight", 0) > 0))


def _telemetry_complete(samples):
    phases = {sample.get("phase") for sample in samples if _has_device_telemetry(sample)}
    active_traffic = any(sample.get("phase") == "during_protocol"
                         and isinstance(sample.get("traffic_evidence"), dict)
                         and sample["traffic_evidence"].get("active_workers")
                         and sample["traffic_evidence"].get("confirmed") is True
                         and _has_device_telemetry(sample) for sample in samples)
    return ({"before_load", "after_load_before_traffic", "after_cleanup"} <= phases
            and active_traffic)


def _calibration_telemetry_complete(summary):
    samples = summary.get("gpu_samples", [])
    phases = {sample.get("phase") for sample in samples if _has_device_telemetry(sample)}
    calibrated_models = {
        sample.get("traffic_evidence", {}).get("model")
        for sample in samples if sample.get("phase") == "after_calibration"
        and _has_device_telemetry(sample)
        and sample.get("traffic_evidence", {}).get("confirmed") is True
    }
    return ({"before_load", "after_load_before_traffic", "after_cleanup"} <= phases
            and calibrated_models == {"Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-1.7B"})


def _assess_calibration_artifact(payload, model, config_path):
    """Independently check the fixed D-run contract before accepting a child result."""
    reasons = []
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        return {"complete": False, "valid": False, "reasons": ["unsupported_artifact_schema"],
                "completed_requests": 0}
    if payload.get("kind") != "vllm_capacity_calibration":
        reasons.append("wrong_artifact_kind")
    if payload.get("complete") is not True:
        reasons.append("sample_collection_incomplete")
    target = payload.get("target", {})
    target = target if isinstance(target, dict) else {}
    if target.get("model") != model:
        reasons.append("model_mismatch")
    if target.get("placement") != "D" or payload.get("client_limited") is not False:
        reasons.append("placement_or_client_limit_mismatch")
    try:
        expected_digest = _sha256(Path(config_path).read_bytes())
        from src.serving_config import load_config
        serving = load_config(config_path)
        model_spec = next((item for item in serving.models.values() if item.id == model), None)
        expected_workers = sorted(worker.id for worker in serving.workers if worker.model == model)
    except OSError:
        expected_digest = None
        model_spec = None
        expected_workers = []
    if target.get("config_sha256") != expected_digest:
        reasons.append("config_digest_mismatch")
    if (model_spec is None or target.get("model_revision") != model_spec.revision
            or target.get("worker_ids") != expected_workers):
        reasons.append("configured_model_identity_mismatch")
    workload = payload.get("workload", {})
    workload = workload if isinstance(workload, dict) else {}
    fixed_workload = {
        "rates_rps": [0.1, 0.2, 0.4], "duration_seconds_per_rate": 30,
        "max_tokens": 32, "max_inflight": 4, "max_pending": 8,
        "request_timeout_seconds": 20, "slo_ms": 10_000,
        "arrival_process": "constant_open_loop",
    }
    if any(workload.get(name) != value for name, value in fixed_workload.items()):
        reasons.append("workload_profile_mismatch")
    warmups = payload.get("warmups", [])
    if (len(warmups) != 3 or any(
            not isinstance(sample, dict) or sample.get("status") != "success"
            or sample.get("http_status") != 200
            or not isinstance(sample.get("response_id"), str)
            or not sample["response_id"].startswith("chatcmpl-")
            or sample.get("finish_reason") not in ("stop", "length")
            or type(sample.get("prompt_tokens")) is not int or sample["prompt_tokens"] < 0
            or type(sample.get("completion_tokens")) is not int
            or not 0 <= sample["completion_tokens"] <= 32
            or (sample.get("finish_reason") == "length" and sample["completion_tokens"] != 32)
            for sample in warmups)):
        reasons.append("warmup_validation_failed")
    steps = payload.get("steps", [])
    steps = steps if isinstance(steps, list) else []
    completed_requests = 0
    if len(steps) != 3:
        reasons.append("rate_step_count_mismatch")
    expected_counts = [3, 6, 12]
    for index, step in enumerate(steps[:3]):
        summary = step.get("summary", {}) if isinstance(step, dict) else {}
        completed_requests += summary.get("completed", 0) if type(summary.get("completed", 0)) is int else 0
        count_fields = ("scheduled", "completed", "submitted", "failed", "rejected",
                        "generator_dropped", "incomplete")
        if (not isinstance(step, dict) or step.get("complete") is not True
                or step.get("offered_rate_rps") != [0.1, 0.2, 0.4][index]
                or any(type(summary.get(name)) is not int for name in count_fields)
                or summary.get("scheduled") != expected_counts[index]
                or summary.get("completed") != expected_counts[index]
                or summary.get("submitted") != expected_counts[index]
                or any(summary.get(name) != 0 for name in
                       ("failed", "rejected", "generator_dropped", "incomplete"))
                or not isinstance(step.get("rows"), list)
                or len(step["rows"]) != expected_counts[index]
                or len({row.get("response_id") for row in step.get("rows", [])
                        if isinstance(row, dict) and isinstance(row.get("response_id"), str)})
                    != expected_counts[index]
                or any(not isinstance(row, dict) or row.get("status") != "success"
                       or row.get("http_status") != 200 or row.get("model") != model
                       or row.get("submitted") is not True or row.get("offered") is not True
                       or not isinstance(row.get("response_id"), str)
                       or not row["response_id"].startswith("chatcmpl-")
                       or type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] < 0
                       or type(row.get("completion_tokens")) is not int
                       or not 0 <= row["completion_tokens"] <= 32
                       or type(row.get("total_tokens")) is not int
                       or row["total_tokens"] != row["prompt_tokens"] + row["completion_tokens"]
                       or row.get("finish_reason") not in ("stop", "length")
                       or (row.get("finish_reason") == "length" and row["completion_tokens"] != 32)
                       for row in step.get("rows", []))):
            reasons.append(f"rate_step_{index + 1}_not_all_valid")
    collection_complete = (payload.get("complete") is True and len(steps) == 3
                           and all(isinstance(step, dict) and step.get("complete") is True
                                   for step in steps))
    return {"complete": collection_complete,
            "valid": not reasons, "reasons": reasons,
            "completed_requests": completed_requests}


def _verify_worker_gpu_assignment(worker_id, expected_uuid, pgid, gpu_processes, pid_groups):
    group_apps = [row for row in gpu_processes if pid_groups.get(row["pid"]) == pgid]
    if not group_apps or any(row.get("gpu_uuid") != expected_uuid for row in group_apps):
        raise RuntimeError(f"Worker {worker_id} compute processes do not all match configured UUID.")
    return group_apps


def _capture_startup_worker_groups(summary, config, process_rows):
    workers = summary.setdefault("worker_processes", {})
    for worker in config.workers:
        existing = workers.get(worker.id, {})
        if existing.get("ownership_status") == "verified":
            continue
        port = urlsplit(worker.endpoint).port
        matches = [row for row in process_rows
                   if _has_exact_port(row.get("command", ""), port)
                   and type(row.get("pgid")) is int and row["pgid"] > 0
                   and row.get("pid") == row.get("pgid")
                   and type(row.get("start_ticks")) is int
                   and _is_gateway_descendant(row, process_rows, summary["gateway"]["pid"])]
        if len(matches) == 1:
            leader = matches[0]
            row = workers.setdefault(worker.id, {})
            identities = {(item["pid"], item["pgid"], item["start_ticks"])
                          for item in row.get("owned_members", [])}
            identities.add((leader["pid"], leader["pgid"], leader["start_ticks"]))
            identities.update((item["pid"], item["pgid"], item["start_ticks"])
                              for item in process_rows
                              if item.get("pgid") == leader["pgid"]
                              and type(item.get("pid")) is int and item["pid"] > 0
                              and type(item.get("start_ticks")) is int and item["start_ticks"] > 0
                              and _is_gateway_descendant(item, process_rows, summary["gateway"]["pid"]))
            workers[worker.id] = {**row, "pid": leader["pid"], "pgid": leader["pgid"],
                                  "start_ticks": leader["start_ticks"],
                                  "owned_members": [{"pid": pid, "pgid": pgid, "start_ticks": ticks}
                                                    for pid, pgid, ticks in sorted(identities)],
                                  "gpu_uuid": worker.gpu_uuid,
                                  "ownership_status": "observed"}
    summary["worker_ownership_complete"] = all(
        type(workers.get(worker.id, {}).get("pgid")) is int
        and workers[worker.id].get("ownership_status") in {"observed", "verified"}
        for worker in config.workers)


def run_placement(placement, repository_sha="unknown", source_sha256="unknown", mode="protocol"):
    """Run a single interactive A-D protocol and persist partial evidence on errors."""
    if mode == "protocol":
        modal.interact()
    if placement not in {"A", "B", "C", "D"}:
        raise ValueError("placement must be A, B, C, or D.")
    if mode not in {"protocol", "calibration"} or (mode == "calibration" and placement != "D"):
        raise ValueError("Calibration mode supports placement D only.")
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    run_dir = RUN_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {"schema_version": 1, "run_id": run_id, "status": "running",
               "placement": placement, "mode": mode, "started_at": datetime.now(timezone.utc).isoformat(),
               "repository_sha": repository_sha, "source_bundle_sha256": source_sha256,
               "provider_termination": {"status": "unknown", "evidence": None},
               "checks": {}, "cases": [], "gpu_samples": [], "worker_processes": {},
               "owned_compute_pids": [], "worker_ownership_complete": True,
               "cleanup": {"status": "not_started"}}
    gateway = protocol = None
    protocol_control_parent = protocol_control_child = None
    cleanup_deadline = None
    deadline = time.monotonic() + APP_BUDGET_SECONDS
    _checkpoint(run_dir, summary, deadline)
    try:
        _ensure_before_deadline(deadline)
        print(f"Placement {placement}: checking cached models and two-T4 runtime.", flush=True)
        summary["cache"] = _prepare_cache()
        _ensure_before_deadline(deadline)
        summary["gateway_dependencies"] = _check_gateway_imports()
        _ensure_before_deadline(deadline)
        devices, environment = _gpu_snapshot(timeout=max(0.1, min(10, deadline - time.monotonic())))
        _ensure_before_deadline(deadline)
        summary["environment"] = environment
        summary["devices"] = devices
        summary["gpu_samples"].append({"phase": "before_load",
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "nvidia_smi": environment["nvidia_smi"]})
        config_path = run_dir / "serving.json"
        config, config_hash = render_config(PROJECT_ROOT / f"configs/serving-{placement.lower()}.json",
                                            config_path, devices)
        summary["config_sha256"] = config_hash
        summary["workers"] = [{"worker": row.id, "model": row.model,
                                "gpu_uuid": row.gpu_uuid, "cuda_device": row.cuda_device,
                                "endpoint": row.endpoint} for row in config.workers]
        _checkpoint(run_dir, summary, deadline)
        _ensure_before_deadline(deadline)
        if mode == "protocol" and not sys.stdin.isatty():
            raise RuntimeError("The eight-case protocol requires an interactive terminal; no gateway started.")

        token = uuid.uuid4().hex
        child_env = {**os.environ, "MULTI_GPU_CONFIG": str(config_path), "MULTI_GPU_MODE": "local",
                     "INFERENCE_API_TOKEN": token, "ROUTING_BACKEND": "python",
                     "INFERENCE_WORKER_STARTUP_LOGS": "1",
                     "INFERENCE_VALIDATION_FAIL_FAST_STARTUP": "1",
                     "INFERENCE_GPU_EVIDENCE_ROOT": str(run_dir / "gpu-runtime"),
                     "INFERENCE_GPU_EVIDENCE_NONCE": uuid.uuid4().hex,
                     **{worker.service_token_env: secrets.token_urlsafe(32)
                        for worker in config.workers}}
        worker_token_names = {worker.service_token_env for worker in config.workers}
        validation_child_env = {name: value for name, value in child_env.items()
                                if name not in worker_token_names}
        gateway_log = run_dir / "gateway.log"
        _ensure_before_deadline(deadline)
        summary["worker_ownership_complete"] = False
        summary["worker_processes"] = {
            worker.id: {"pid": None, "pgid": None, "gpu_uuid": worker.gpu_uuid,
                        "ownership_status": "unknown"}
            for worker in config.workers}
        gateway = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.model_router:create_app", "--factory",
             "--host", "127.0.0.1", "--port", "8000", "--workers", "1", "--no-access-log"],
            cwd=PROJECT_ROOT, env=child_env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        gateway_log_thread = threading.Thread(target=_drain_output,
                                              args=(gateway.stdout, gateway_log), daemon=True)
        gateway_log_thread.start()
        summary["gateway"] = {"pid": gateway.pid, "pgid": gateway.pid, "endpoint": "http://127.0.0.1:8000"}
        print("Starting model workers; waiting up to 360 seconds for readiness.", flush=True)
        ready_deadline = min(deadline, time.monotonic() + STARTUP_LIMIT_SECONDS)
        while time.monotonic() < ready_deadline:
            if gateway.poll() is not None:
                raise RuntimeError(f"Gateway exited during startup ({gateway.returncode}).")
            try:
                _capture_startup_worker_groups(
                    summary, config, _process_table(timeout=max(0.1, min(5, deadline - time.monotonic()))))
            except (OSError, subprocess.SubprocessError, ValueError):
                summary["worker_ownership_complete"] = False
            try:
                _ensure_before_deadline(deadline)
                candidate_metrics = _gateway_metrics(
                    token, timeout=max(0.1, min(5, deadline - time.monotonic())),
                    path="/validation/startup-diagnostics")
                summary["startup_metrics"] = candidate_metrics
                states = candidate_metrics.get("workers", {})
                failed_workers = [worker_id for worker_id, state in states.items()
                                  if state.get("state") == "unavailable"]
                if failed_workers:
                    raise RuntimeError("Workers failed startup: " + ", ".join(sorted(failed_workers))
                                       + ". See startup_metrics for redacted diagnostics.")
                if (set(states) == {row.id for row in config.workers}
                        and all(states[row.id].get("state") == "ready"
                                for row in config.workers)):
                    with urllib.request.urlopen(
                            "http://127.0.0.1:8000/ready",
                            timeout=max(0.1, min(2, deadline - time.monotonic()))) as response:
                        if response.status == 200:
                            break
            except (OSError, ValueError, urllib.error.URLError):
                pass
            _deadline_sleep(1, ready_deadline)
        else:
            raise TimeoutError("Every configured worker did not become ready within 360 seconds.")
        print("Both model workers are ready; verifying runtime GPU ownership.", flush=True)
        summary["checks"]["gateway_ready"] = True
        summary["startup_metrics"] = candidate_metrics
        _ensure_before_deadline(deadline)
        summary["gpu_processes_before_protocol"] = _gpu_processes(timeout=max(0.1, min(10, deadline - time.monotonic())))
        process_rows = _process_table(timeout=max(0.1, min(10, deadline - time.monotonic())))
        process_groups = {row["pid"]: row["pgid"] for row in process_rows}
        worker_processes = {}
        for worker in config.workers:
            ownership = summary["worker_processes"].get(worker.id, {})
            leader_row = next((row for row in process_rows
                               if row.get("pid") == ownership.get("pid")
                               and row.get("pgid") == ownership.get("pgid")
                               and row.get("start_ticks") == ownership.get("start_ticks")
                               and row.get("pid") == row.get("pgid")
                               and _has_exact_port(row.get("command", ""),
                                                   urlsplit(worker.endpoint).port)
                               and _is_gateway_descendant(row, process_rows, gateway.pid)), None)
            if leader_row is None:
                raise RuntimeError(f"Worker {worker.id} has no verifiable owned process group.")
            leader = pgid = leader_row["pid"]
            from src.gpu_runtime_evidence import (
                runtime_evidence_diagnostics, verify_runtime_evidence,
            )
            runtime_evidence_dir = run_dir / "gpu-runtime" / worker.id
            try:
                runtime = verify_runtime_evidence(
                    runtime_evidence_dir, worker,
                    child_env["INFERENCE_GPU_EVIDENCE_NONCE"], pgid, process_rows)
            except (OSError, ValueError, RuntimeError) as error:
                evidence_paths = list(runtime_evidence_dir.glob("*.json"))
                if len(evidence_paths) == 1 and evidence_paths[0].stat().st_size <= 4096:
                    try:
                        record = json.loads(evidence_paths[0].read_text(encoding="utf-8"))
                        summary.setdefault("runtime_identity_diagnostics", {})[worker.id] = (
                            runtime_evidence_diagnostics(
                                record, worker, child_env["INFERENCE_GPU_EVIDENCE_NONCE"], pgid))
                        _checkpoint(run_dir, summary, deadline)
                    except (OSError, ValueError, RuntimeError):
                        pass
                raise error
            raw_gpu_rows = summary["gpu_processes_before_protocol"]
            correlated = [row for row in raw_gpu_rows if process_groups.get(row["pid"]) == pgid]
            if correlated:
                _verify_worker_gpu_assignment(worker.id, worker.gpu_uuid, pgid,
                                              raw_gpu_rows, process_groups)
            assigned = [{"pid": runtime["pid"], "gpu_uuid": runtime["gpu_uuid"],
                         "source": runtime["source"]}]
            # PID 1 may alias multiple engine processes in the provider namespace.
            # Preserve provider rows without claiming they identify local workers.
            owned_members = {(item["pid"], item["pgid"], item["start_ticks"])
                              for item in ownership.get("owned_members", [])}
            owned_members.update((item["pid"], item["pgid"], item["start_ticks"])
                                 for item in process_rows
                                 if item.get("pgid") == pgid
                                 and type(item.get("pid")) is int and item["pid"] > 0
                                 and type(item.get("start_ticks")) is int and item["start_ticks"] > 0
                                 and _is_gateway_descendant(item, process_rows, gateway.pid))
            worker_processes[worker.id] = {
                "pid": leader, "pgid": pgid, "start_ticks": leader_row["start_ticks"],
                "owned_members": [{"pid": pid, "pgid": member_pgid, "start_ticks": ticks}
                                  for pid, member_pgid, ticks in sorted(owned_members)],
                "ownership_status": "verified",
                "gpu_compute_processes": assigned, "gpu_uuid": worker.gpu_uuid,
                "runtime_gpu_evidence": runtime,
                "provider_pid_mapping": "correlated" if correlated else "unavailable",
                "processes": _worker_process_evidence(
                    worker.id, pgid, worker.gpu_uuid, process_rows, assigned)}
        summary["worker_processes"] = worker_processes
        summary["worker_ownership_complete"] = True
        summary["owned_compute_pids"] = sorted({row["pid"] for worker in worker_processes.values()
                                                for row in worker["gpu_compute_processes"]})
        summary["ready_at"] = datetime.now(timezone.utc).isoformat()
        _ensure_before_deadline(deadline)
        summary["gpu_samples"].append({"phase": "after_load_before_traffic",
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "nvidia_smi": _gpu_snapshot(timeout=max(0.1, min(10, deadline - time.monotonic())))[1]["nvidia_smi"]})
        _checkpoint(run_dir, summary, deadline)
        _ensure_before_deadline(deadline)

        if mode == "calibration":
            calibration_dir = run_dir / "capacity-calibration"
            calibration_dir.mkdir(mode=0o700)
            summary["calibrations"] = {}
            summary["checks"]["gateway_ready"] = True
            for label, model in (("small", "Qwen/Qwen2.5-0.5B-Instruct"),
                                 ("large", "Qwen/Qwen3-1.7B")):
                _ensure_before_deadline(deadline)
                output_path = calibration_dir / f"{label}.json"
                command = [sys.executable, "-m", "benchmarks.capacity_calibration",
                           "--url", "http://127.0.0.1:8000", "--config", str(config_path),
                           "--model", model, "--rate", "0.1", "--rate", "0.2", "--rate", "0.4",
                           "--duration", "30", "--max-inflight", "4", "--max-pending", "8",
                           "--warmups", "3", "--timeout", "20", "--slo-ms", "10000",
                           "--output", str(output_path)]
                remaining = deadline - time.monotonic() - CLEANUP_RESERVE_SECONDS - FINAL_SUMMARY_RESERVE_SECONDS
                if remaining <= 5:
                    raise TimeoutError("Insufficient application budget for capacity calibration.")
                command.extend(["--run-timeout", str(remaining - 5)])
                print(f"Calibrating {label}: three 30-second rate steps.", flush=True)
                try:
                    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=validation_child_env,
                                               capture_output=True, text=True, timeout=remaining, check=False)
                except subprocess.TimeoutExpired as error:
                    def decoded(value):
                        return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
                    completed = subprocess.CompletedProcess(command, 124,
                                                            decoded(error.stdout), decoded(error.stderr))
                except OSError as error:
                    completed = subprocess.CompletedProcess(command, 125, "",
                                                            f"child_start_failed:{type(error).__name__}")
                log_path = calibration_dir / f"{label}.log"
                log_path.write_bytes(_sanitize_log((completed.stdout + completed.stderr).encode()))
                record = {"model": model, "exit_code": completed.returncode,
                          "output": str(output_path), "log_tail": _tail(log_path)}
                partial_path = Path(str(output_path) + ".partial.json")
                artifact_path = output_path if output_path.exists() else partial_path
                if artifact_path.exists():
                    try:
                        from benchmarks.workload_generator.executor import _strict_json
                        calibration_payload = _strict_json(artifact_path.read_bytes())
                        assessment = _assess_calibration_artifact(calibration_payload, model, config_path)
                    except (OSError, ValueError, TypeError):
                        calibration_payload = None
                        assessment = {"complete": False, "valid": False,
                                      "reasons": ["artifact_unreadable"], "completed_requests": 0}
                    record.update({"artifact": str(artifact_path),
                                   "collection_complete": assessment["complete"],
                                   "calibration_passed": assessment["valid"],
                                   "validation_reasons": assessment["reasons"]})
                    total_completed = assessment["completed_requests"]
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        _, gpu_environment = _gpu_snapshot(timeout=min(10, remaining))
                        summary["gpu_samples"].append({
                            "phase": "after_calibration",
                            "recorded_at": datetime.now(timezone.utc).isoformat(),
                            "nvidia_smi": gpu_environment["nvidia_smi"],
                            "traffic_evidence": {"model": model, "completed_requests": total_completed,
                                                 "confirmed": record["calibration_passed"]
                                                     and total_completed == 21},
                        })
                summary["calibrations"][label] = record
                _checkpoint(run_dir, summary, deadline - CLEANUP_RESERVE_SECONDS)
                if completed.returncode != 0 or not record.get("calibration_passed"):
                    raise RuntimeError(f"Capacity calibration for {label} failed its complete-sample validation.")
            summary["checks"]["both_model_calibrations"] = True
            summary["status"] = "completed"
            return summary

        from src.workload_spec import build_workload
        workloads = {}
        for name, model in (("small", "Qwen/Qwen2.5-0.5B-Instruct"),
                            ("large", "Qwen/Qwen3-1.7B")):
            workload_path = run_dir / f"{name}-workload.json"
            _ensure_before_deadline(deadline)
            workload_payload = json.dumps(build_workload(model), indent=2) + "\n"
            _ensure_before_deadline(deadline)
            workload_path.write_text(workload_payload, encoding="utf-8")
            workloads[name] = workload_path
        summary["workloads"] = {
            name: {"sha256": _sha256(path.read_bytes()), "path": str(path)}
            for name, path in workloads.items()
        }
        _checkpoint(run_dir, summary, deadline)
        _ensure_before_deadline(deadline)
        worker_token_names = {worker.service_token_env for worker in config.workers}
        validation_child_env = {name: value for name, value in child_env.items()
                                if name not in worker_token_names}
        integration_env = {**validation_child_env, "RUN_MULTI_GPU_TESTS": "1",
                           "MULTI_GPU_INTEGRATION_URL": "http://127.0.0.1:8000"}
        integration = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests",
             "-p", "test_multi_gpu_integration.py", "-v"],
            cwd=PROJECT_ROOT, env=integration_env, capture_output=True, text=True,
            timeout=min(240, deadline - time.monotonic()), check=False,
        )
        integration_output = (integration.stdout + integration.stderr).encode()
        (run_dir / "integration.log").write_bytes(_sanitize_log(integration_output))
        summary["integration"] = {"exit_code": integration.returncode,
                                  "log_tail": _tail(run_dir / "integration.log")}
        _ensure_before_deadline(deadline)
        if integration.returncode != 0:
            raise RuntimeError("Two-model integration checks failed.")
        summary["checks"]["two_model_integration"] = True
        _checkpoint(run_dir, summary, deadline)
        _ensure_before_deadline(deadline)
        failure_worker = {"A": "large-1", "B": "small-1", "C": "large-1", "D": "small-0"}[placement]
        protocol_path = run_dir / "protocol.json"
        protocol_log = run_dir / "protocol.log"
        print("Starting the interactive eight-case protocol; its prompts will be echoed here.", flush=True)
        _ensure_before_deadline(deadline)
        protocol_control_parent, protocol_control_child = socket.socketpair()
        protocol = subprocess.Popen(
            [sys.executable, "-m", "benchmarks.multi_gpu_serving", "--url", "http://127.0.0.1:8000",
             "--config", str(config_path), "--small-workload", str(workloads["small"]),
             "--large-workload", str(workloads["large"]),
             "--failure-worker", failure_worker,
             "--runner-control-fd", str(protocol_control_child.fileno()),
             "--output", str(protocol_path)],
            cwd=PROJECT_ROOT, env=validation_child_env, stdin=None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=(protocol_control_child.fileno(),),
        )
        protocol_control_child.close()
        protocol_control_child = None
        protocol_control_parent.settimeout(5)
        control_buffer = bytearray()
        control_eof = False
        gateway_stop_acknowledged = False
        protocol_log_thread = threading.Thread(target=_drain_output,
                                               args=(protocol.stdout, protocol_log),
                                               kwargs={"echo": True}, daemon=True)
        protocol_log_thread.start()
        while protocol.poll() is None:
            if control_eof:
                raise RuntimeError("Protocol runner-control channel closed unexpectedly.")
            readable, _, _ = select.select([protocol_control_parent], [], [], 0)
            if readable:
                chunk = protocol_control_parent.recv(4097)
                if not chunk:
                    control_eof = True
                    if control_buffer:
                        raise RuntimeError("Protocol runner-control request was truncated.")
                    _wait_protocol_after_control_eof(
                        protocol, deadline, gateway_stop_acknowledged=gateway_stop_acknowledged)
                    break
                else:
                    control_buffer.extend(chunk)
                    if len(control_buffer) > 4096:
                        raise RuntimeError("Protocol runner-control request exceeded its limit.")
                    while b"\n" in control_buffer:
                        raw_action, _, remainder = control_buffer.partition(b"\n")
                        control_buffer[:] = remainder
                        try:
                            request = json.loads(raw_action)
                            response = _handle_protocol_action(
                                request, failure_worker, summary["worker_processes"], gateway, deadline)
                            gateway_stop_acknowledged |= (request.get("action") == "stop_gateway"
                                                          and response.get("ok") is True)
                        except Exception as action_error:
                            response = {"ok": False, "error": type(action_error).__name__}
                        protocol_control_parent.sendall(json.dumps(response).encode() + b"\n")
            if time.monotonic() >= deadline:
                raise TimeoutError("The 900-second application deadline expired during protocol.")
            if not any(sample.get("traffic_evidence", {}).get("confirmed")
                       for sample in summary["gpu_samples"] if isinstance(sample.get("traffic_evidence"), dict)):
                try:
                    before = _gateway_metrics(token,
                        timeout=max(0.1, min(5, deadline - time.monotonic())))
                    _ensure_before_deadline(deadline)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    gpu_data = _gpu_snapshot(timeout=max(0.1, min(10, remaining)))
                    after = _gateway_metrics(token, timeout=max(0.1, min(5, deadline - time.monotonic())))
                    active_workers = _confirmed_active_workers(before, after)
                    if active_workers:
                        summary["gpu_samples"].append({"phase": "during_protocol",
                            "recorded_at": datetime.now(timezone.utc).isoformat(),
                            "traffic_evidence": {"active_workers": active_workers, "confirmed": True,
                                "metrics_before": before["worker_requests"],
                                "metrics_after": after["worker_requests"]},
                            "nvidia_smi": gpu_data[1]["nvidia_smi"]})
                        _checkpoint(run_dir, summary, deadline)
                except (OSError, ValueError, urllib.error.URLError):
                    pass
            time.sleep(0.2)
        protocol_log_thread.join(timeout=5)
        if protocol_path.exists():
            payload = json.loads(protocol_path.read_text(encoding="utf-8"))
            summary["cases"] = payload.get("cases", [])
            if gateway is None:
                observed_gateway_status = None
            else:
                try:
                    observed_gateway_status = gateway.wait(timeout=10)
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError("Gateway did not exit after the interactive shutdown confirmation.") from error
            expected_gateway_status = payload.get("lifecycle", {}).get("cleanup", {}).get("gateway_exit_status")
            if observed_gateway_status != expected_gateway_status:
                raise RuntimeError("Gateway process exit status does not match lifecycle evidence.")
            summary["protocol"] = payload
            summary["protocol_sha256"] = _sha256(protocol_path.read_bytes())
            if protocol.returncode != 0:
                raise RuntimeError("The eight-case protocol reported failure.")
            if payload.get("status") != "completed":
                raise RuntimeError("The eight-case protocol did not complete all checks.")
            summary["checks"]["eight_case_protocol"] = True
        else:
            raise RuntimeError(f"Protocol exited without its artifact ({protocol.returncode}).")
        summary["status"] = "running"
    except BaseException as error:
        if gateway is not None and not summary.get("worker_ownership_complete"):
            try:
                _capture_startup_worker_groups(
                    summary, config, _process_table(timeout=max(0.1, min(5, deadline - time.monotonic()))))
            except Exception as ownership_error:
                summary["worker_ownership_error"] = type(ownership_error).__name__
        _record_failure(summary, error)
        if gateway is not None and locals().get("token"):
            try:
                summary["startup_metrics"] = _gateway_metrics(
                    token, timeout=max(0.1, min(5, deadline - time.monotonic())),
                    path="/validation/startup-diagnostics")
            except (OSError, ValueError, urllib.error.URLError):
                pass
        cleanup_deadline = time.monotonic() + CLEANUP_RESERVE_SECONDS
        try:
            _checkpoint(run_dir, summary, min(cleanup_deadline, time.monotonic() + 2))
        except Exception as checkpoint_error:
            summary["failure_checkpoint_error"] = type(checkpoint_error).__name__
    finally:
        for control_socket in (protocol_control_child, protocol_control_parent):
            if control_socket is not None:
                control_socket.close()
        cleanup_deadline = cleanup_deadline or time.monotonic() + CLEANUP_RESERVE_SECONDS
        summary["cleanup"]["status"] = "running"
        try:
            coordinated = _cleanup_owned_groups(
                protocol, gateway, summary.get("worker_processes", {}), deadline=cleanup_deadline)
            summary["cleanup"].update(coordinated)
        except Exception as error:
            summary["cleanup"]["status"] = "unknown"
            summary["cleanup"]["cleanup_coordinator_error_type"] = type(error).__name__
        try:
            remaining = cleanup_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Cleanup deadline expired before process inspection.")
            post_groups = _process_groups(timeout=min(10, remaining))
            summary["cleanup"]["worker_pgid_members_after"] = {
                worker_id: sorted(pid for pid, pgid in post_groups.items() if pgid == row["pgid"])
                for worker_id, row in summary.get("worker_processes", {}).items()
            }
        except Exception as error:
            summary["cleanup"]["worker_pgid_members_after"] = None
            summary["cleanup"]["process_table_error"] = type(error).__name__
        try:
            remaining = cleanup_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Cleanup deadline expired before GPU process inspection.")
            summary["cleanup"]["gpu_processes_after"] = _gpu_processes(timeout=min(10, remaining))
            remaining_owned = sorted(set(summary.get("owned_compute_pids", [])) &
                                      {row["pid"] for row in summary["cleanup"]["gpu_processes_after"]})
            summary["cleanup"]["owned_compute_pids_remaining"] = remaining_owned
            groups_stopped = all(row.get("gone") is True
                                 for row in summary["cleanup"].get("worker_process_groups", {}).values())
            members_after = summary["cleanup"].get("worker_pgid_members_after")
            groups_empty = (isinstance(members_after, dict)
                            and all(not pids for pids in members_after.values()))
            runner_stopped = all(summary["cleanup"].get(name) is None
                                 or summary["cleanup"].get(name, {}).get("gone") is True
                                 for name in ("protocol", "gateway"))
            summary["cleanup"]["status"] = (
                "complete" if summary["cleanup"].get("worker_ownership_complete") is True
                and not remaining_owned and groups_stopped and groups_empty and runner_stopped
                else "failed")
        except Exception as error:
            summary["cleanup"]["status"] = "unknown"
            summary["cleanup"]["gpu_probe_error"] = type(error).__name__
        for thread_name in ("gateway_log_thread", "protocol_log_thread"):
            thread = locals().get(thread_name)
            if thread is not None:
                thread.join(timeout=max(0, min(5, cleanup_deadline - time.monotonic())))
        if not _cleanup_complete(summary["cleanup"]) and summary["status"] == "completed":
            summary["status"] = "failed"
        if summary["status"] == "running":
            summary["status"] = "completed" if _cleanup_complete(summary["cleanup"]) else "failed"
        try:
            remaining = cleanup_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Cleanup deadline expired before final GPU sample.")
            post_devices, post_environment = _gpu_snapshot(timeout=min(10, remaining))
            summary["gpu_samples"].append({"phase": "after_cleanup",
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "nvidia_smi": post_environment["nvidia_smi"]})
        except Exception as error:
            summary["gpu_samples"].append({"phase": "after_cleanup", "status": "unknown",
                "reason": type(error).__name__, "recorded_at": datetime.now(timezone.utc).isoformat()})
        telemetry_complete = (_calibration_telemetry_complete(summary) if mode == "calibration"
                             else _telemetry_complete(summary["gpu_samples"]))
        if summary["status"] in {"running", "completed"} and not telemetry_complete:
            summary["status"] = "failed"
            summary.setdefault("error", {"type": "TelemetryIncomplete",
                                          "message": "Required per-device GPU telemetry is incomplete."})
        if summary["status"] == "completed" and summary["provider_termination"]["status"] != "confirmed":
            summary["status"] = "pending"
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        summary["logs"] = {name: _tail(run_dir / f"{name}.log") for name in ("gateway", "protocol", "integration")}
        _checkpoint(run_dir, summary, cleanup_deadline)
    return summary


@app.function(cpu=0.25, memory=256, timeout=60, retries=0)
def interactive_stdin_probe():
    """Verify Modal stdin forwarding without allocating a GPU."""
    modal.interact()
    if not sys.stdin.isatty():
        raise RuntimeError("Modal interactive stdin is unavailable.")
    input("Interactive stdin probe: press Enter to continue. ")
    return {"status": "interactive_stdin_verified"}


@app.function(image=image, gpu="T4:2", cpu=4, memory=8192, max_containers=1,
              min_containers=0, scaledown_window=2, timeout=PROVIDER_TIMEOUT_SECONDS,
              retries=0, volumes={"/opt/huggingface": cache_volume,
                                  "/opt/validation-runs": result_volume})
def validate(placement: str, repository_sha: str, source_sha256: str, mode: str = "protocol"):
    return run_placement(placement, repository_sha, source_sha256, mode)


def _observe_provider_termination(deadline):
    if not app.app_id:
        return {"status": "unknown", "reason": "app_id_unavailable"}
    stop_async = getattr(app.stop, "aio", None)
    info_async = getattr(app.info, "aio", None)
    if stop_async is None or info_async is None:
        return {"status": "unknown", "reason": "bounded_provider_api_unavailable"}

    async def observe():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        await asyncio.wait_for(stop_async(), timeout=remaining)
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            info = await asyncio.wait_for(info_async(refresh=True), timeout=remaining)
            raw_state = info.lifecycle.state
            state = getattr(raw_state, "name", None) or str(raw_state).rsplit(".", 1)[-1]
            if state.upper() == "STOPPED":
                return {"status": "confirmed", "app_id": info.app_id,
                        "state": "STOPPED", "observed_at": datetime.now(timezone.utc).isoformat()}
            await asyncio.sleep(min(0.5, max(0, deadline - time.monotonic())))
        return None

    try:
        result = asyncio.run(observe())
        return result or {"status": "unknown", "reason": "termination_not_observed"}
    except Exception as error:
        return {"status": "unknown", "reason": type(error).__name__}


def _publish_final_summary(summary, deadline):
    if deadline <= time.monotonic():
        raise TimeoutError("Provider finalization deadline expired before evidence upload.")
    pending = {**summary, "status": "pending" if summary.get("status") == "completed" else summary.get("status")}
    payload = json.dumps(pending, indent=2, allow_nan=False).encode() + b"\n"
    _volume_write(payload, f"/{summary['run_id']}/summary-v1.json", deadline)


def _volume_write(payload, path, deadline):
    async def write():
        async with result_volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(payload), path)

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Provider finalization deadline expired before volume write.")
    asyncio.run(asyncio.wait_for(write(), timeout=remaining))
    if deadline <= time.monotonic():
        raise TimeoutError("Provider finalization deadline expired during volume write.")


def _write_local_final_summary(summary, deadline, path=None):
    path = Path(path) if path is not None else (
        Path.cwd() / "two-gpu-validation-results" / summary["run_id"] / "summary-v1.json")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
            output.flush()
            os.fsync(output.fileno())
        if time.monotonic() >= deadline:
            summary["status"] = "incomplete"
            with temporary.open("wb") as output:
                output.write((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
            temporary = None
            raise TimeoutError("Local finalization deadline expired before summary replacement.")
        os.replace(temporary, path)
        temporary = None
        if time.monotonic() >= deadline:
            summary["status"] = "incomplete"
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
                output.write((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
            temporary = None
            raise TimeoutError("Local finalization deadline expired during summary replacement.")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _finalize_provider_run(summary, deadline, local_path=None):
    evidence = _observe_provider_termination(deadline)
    summary["provider_termination"] = evidence
    checks = summary.get("checks", {})
    eligible = (
        summary.get("status") in {"pending", "completed"}
        and bool(checks) and all(checks.values())
        and _cleanup_complete(summary.get("cleanup", {}))
        and evidence.get("status") == "confirmed"
        and time.monotonic() < deadline
    )
    if summary.get("status") in {"pending", "completed"} and not eligible:
        summary["status"] = "pending" if evidence.get("status") != "confirmed" else "incomplete"
    try:
        _publish_final_summary(summary, deadline - FINAL_SUMMARY_RESERVE_SECONDS)
    except Exception as error:
        evidence["summary_persist_error"] = type(error).__name__
        try:
            _publish_final_summary(summary, deadline)
        except Exception as evidence_error:
            evidence["summary_error_persist_error"] = type(evidence_error).__name__
    if eligible:
        summary["status"] = "completed"
    try:
        _write_local_final_summary(summary, deadline, local_path)
    except Exception as error:
        summary["status"] = "incomplete"
        evidence["local_summary_persist_error"] = type(error).__name__
    return summary


@app.local_entrypoint()
def main(placement: str = None, probe_interactive_stdin: bool = False,
         calibrate_capacity: bool = False):
    if probe_interactive_stdin:
        print(json.dumps(interactive_stdin_probe.remote(), indent=2))
        return
    if placement not in {"A", "B", "C", "D"}:
        raise ValueError("Hardware validation requires placement A, B, C, or D.")
    mode = "calibration" if calibrate_capacity else "protocol"
    if mode == "calibration" and placement != "D":
        raise ValueError("Capacity calibration currently supports placement D only.")
    try:
        repository_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5).strip()
    except (subprocess.SubprocessError, OSError):
        repository_sha = "unknown"
    if mode == "calibration":
        print(json.dumps({"placement": "D", "mode": mode, "gpu": "T4:2",
                          "rates_rps": [0.1, 0.2, 0.4], "seconds_per_rate": 30,
                          "models": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-1.7B"],
                          "application_deadline_seconds": APP_BUDGET_SECONDS,
                          "emergency_stop": "modal app stop <app-id printed at initialization>"}, indent=2))
        if input("Type RUN-CALIBRATION to approve this exact allocation: ") != "RUN-CALIBRATION":
            raise ValueError("Allocation not confirmed.")
    result = validate.remote(placement, repository_sha, source_bundle_hash(), mode)
    result = _finalize_provider_run(result, time.monotonic() + 58)
    print(json.dumps({"run_id": result["run_id"], "status": result["status"],
                      "placement": result["placement"], "checks": result["checks"],
                      "cleanup_status": result.get("cleanup", {}).get("status"),
                      "provider_termination": result["provider_termination"]}, indent=2))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
