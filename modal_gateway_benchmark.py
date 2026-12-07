"""Run the matched six-arm Python/Rust gateway comparison on one Modal T4:2 host.

The local entrypoint requires the exact text ``RUN-T4-COMPARISON`` before it
starts a GPU Sandbox. The Sandbox runs the comparison inside one container so
all arms share the same observed GPUs and config bytes.
"""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import Request, urlopen
import uuid

import modal

ROOT = Path(__file__).parent
PROJECT_ROOT = ROOT
CONTAINER_PROJECT_ROOT = Path("/root/inference-platform")
HF_ROOT = Path("/opt/huggingface")
RESULT_ROOT = Path("/opt/validation-runs/gateway-benchmarks")
RESULT_VOLUME_NAME = "inference-two-gpu-validation-evidence"
RUST_BINARY = PROJECT_ROOT / "rust-gateway/target/release/rust-gateway"
RUST_VERSION = "1.95.0"
APP_TIMEOUT_SECONDS = 10_800
STARTUP_TIMEOUT_SECONDS = 360
ARM_TIMEOUT_SECONDS = 1_500
PROCESS_STOP_TIMEOUT_SECONDS = 60
ARM_ORDER = (
    ("python", 1),
    ("rust", 1),
    ("rust", 2),
    ("python", 2),
    ("python", 3),
    ("rust", 3),
)
UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]{36}$")
PYTHON_ALIAS_SETUP = (
    'RUN ln -s "$(command -v python3)" "$(dirname "$(command -v python3)")/python"'
)
BASE_IMAGE = "vllm/vllm-openai@sha256:91ee972ab751fb7180bc71c175865e36b091686600dca783d52b2511399810b3"

app = modal.App("inference-gateway-benchmark")
cache_volume = modal.Volume.from_name(
    "inference-huggingface-cache", version=2, create_if_missing=True
)
result_volume = modal.Volume.from_name(RESULT_VOLUME_NAME, create_if_missing=True)


def _ignore_source_path(path):
    path = Path(path)
    if path.is_absolute():
        try:
            relative = path.relative_to(ROOT)
        except ValueError:
            return True
    else:
        relative = path
    if ".." in relative.parts:
        return True
    ignored = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "build-env",
        "dist",
        "target",
        "node_modules",
        ".ua",
        "benchmark-results",
        "models",
        "two-gpu-validation-results",
    }
    return (
        bool(ignored.intersection(relative.parts))
        or any(
            part.startswith(".env") and part != ".env.example"
            for part in relative.parts
        )
        or relative.name == ".DS_Store"
        or relative.suffix in {".pyc", ".bin", ".safetensors", ".gguf"}
    )


image = (
    modal.Image.from_registry(
        BASE_IMAGE, setup_dockerfile_commands=[PYTHON_ALIAS_SETUP]
    )
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(HF_ROOT),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_NO_USAGE_STATS": "1",
            "ROUTING_BACKEND": "python",
            "PYTHONPATH": str(CONTAINER_PROJECT_ROOT),
        }
    )
    .add_local_dir(
        ROOT,
        str(CONTAINER_PROJECT_ROOT),
        copy=True,
        ignore=lambda path: _ignore_source_path(Path(path)),
    )
    .add_local_python_source("modal_hf_cache", copy=True)
    .uv_pip_install("modal")
    .apt_install("curl", "build-essential")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "
        + RUST_VERSION,
        "export PATH=/root/.cargo/bin:$PATH && cargo build --locked --release --manifest-path "
        + str(CONTAINER_PROJECT_ROOT / "rust-gateway/Cargo.toml"),
    )
)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _normalize_uuid(value):
    if isinstance(value, str) and UUID_RE.fullmatch(value):
        return value
    if isinstance(value, uuid.UUID):
        return f"GPU-{value}"
    if isinstance(value, bytes) and len(value) == 16:
        return f"GPU-{uuid.UUID(bytes=value)}"
    return None


def _gpu_devices():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("The Modal allocation must expose exactly two CUDA devices.")
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    inventory = []
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if (
            len(fields) != 3
            or not fields[0].isdecimal()
            or not UUID_RE.fullmatch(fields[1])
            or fields[2] not in {"Tesla T4", "NVIDIA T4"}
        ):
            raise RuntimeError(
                "Modal did not report two identifiable Tesla T4 devices."
            )
        inventory.append(
            {"index": int(fields[0]), "uuid": fields[1], "name": "Tesla T4"}
        )
    if len(inventory) != 2 or len({row["uuid"] for row in inventory}) != 2:
        raise RuntimeError("Modal did not report exactly two distinct T4 UUIDs.")
    if any(
        torch.cuda.get_device_name(index) not in {"Tesla T4", "NVIDIA T4"}
        for index in range(2)
    ):
        raise RuntimeError("CUDA ordinals do not both identify Tesla T4 devices.")

    by_uuid = {row["uuid"]: row for row in inventory}
    by_index = {str(row["index"]): row["uuid"] for row in inventory}
    properties = [torch.cuda.get_device_properties(index) for index in range(2)]
    property_uuids = [_normalize_uuid(getattr(row, "uuid", None)) for row in properties]
    if all(property_uuids):
        mapped = property_uuids
    else:
        visible = [
            value.strip()
            for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if value.strip()
        ]
        if len(visible) == 2 and all(UUID_RE.fullmatch(value) for value in visible):
            mapped = visible
        elif len(visible) == 2 and all(value.isdecimal() for value in visible):
            try:
                mapped = [by_index[value] for value in visible]
            except KeyError as error:
                raise RuntimeError(
                    "CUDA_VISIBLE_DEVICES index is not in nvidia-smi inventory."
                ) from error
        elif len(inventory) == 2:
            mapped = [
                row["uuid"] for row in sorted(inventory, key=lambda row: row["index"])
            ]
        else:
            raise RuntimeError("Cannot map CUDA ordinals to physical GPU UUIDs.")
    if len(set(mapped)) != 2 or any(value not in by_uuid for value in mapped):
        raise RuntimeError("CUDA ordinals do not map to the observed T4 UUIDs.")
    if any(
        value is not None and value != mapped[index]
        for index, value in enumerate(property_uuids)
    ):
        raise RuntimeError("PyTorch UUID evidence conflicts with CUDA ordinal mapping.")
    devices = [
        {"cuda_ordinal": ordinal, "uuid": value, "name": "Tesla T4"}
        for ordinal, value in enumerate(mapped)
    ]
    return devices


def _render_config(run_dir, devices):
    from src.serving_config import load_config

    template = json.loads(
        (PROJECT_ROOT / "configs/serving-a.json").read_text(encoding="utf-8")
    )
    template["hosts"]["local"]["gpu_uuids"] = [row["uuid"] for row in devices]
    for worker in template["workers"]:
        worker["gpu_uuid"] = devices[worker["cuda_device"]]["uuid"]
    path = Path(run_dir) / "serving-a-live.json"
    raw = (json.dumps(template, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    path.chmod(0o600)
    load_config(path)
    return path, hashlib.sha256(raw).hexdigest()


def _runtime_manifest(implementation, devices):
    import torch

    worker = {
        "python": sys.version.split()[0],
        "torch": _package_version("torch"),
        "vllm": _package_version("vllm"),
        "cuda": str(torch.version.cuda),
    }
    hardware = {
        "kind": "two-t4",
        "devices": [{"uuid": row["uuid"], "name": row["name"]} for row in devices],
    }
    if implementation == "python":
        gateway = {
            "python": {
                "python": sys.version.split()[0],
                "fastapi": _package_version("fastapi"),
                "uvicorn": _package_version("uvicorn"),
            }
        }
    else:
        version = subprocess.check_output(
            ["/root/.cargo/bin/rustc", "--version"], text=True
        ).strip()
        gateway = {
            "rust": {
                "rustc": version,
                "release_binary_sha256": _sha256_file(RUST_BINARY),
            }
        }
    return {"worker": worker, "hardware": hardware, "gateway": gateway}


def _request_json(url, token, timeout=5):
    headers = {"authorization": f"Bearer {token}"}
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read())


def _wait_ready(
    endpoint,
    token,
    process,
    expected_workers,
    timeout=STARTUP_TIMEOUT_SECONDS,
    *,
    require_revision=True,
):
    deadline = time.monotonic() + timeout
    last_error = "not_ready"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Gateway owner exited before readiness.")
        try:
            health_status, health = _request_json(endpoint + "/health", token)
            ready_status, ready = _request_json(endpoint + "/ready", token)
            metrics_status, metrics = _request_json(endpoint + "/metrics", token)
            if (
                health_status == ready_status == metrics_status == 200
                and health.get("status") == "alive"
                and ready.get("status") == "ready"
            ):
                workers = metrics.get("workers", {})
                if set(workers) == set(expected_workers) and all(
                    workers[worker_id].get("state") == "ready"
                    and workers[worker_id].get("model") == expected["model"]
                    and (
                        not require_revision
                        or workers[worker_id].get("revision") == expected["revision"]
                    )
                    and (
                        workers[worker_id].get("physical_gpu_uuid")
                        or workers[worker_id].get("gpu_uuid")
                    )
                    == expected["gpu_uuid"]
                    for worker_id, expected in expected_workers.items()
                ):
                    return metrics
        except (OSError, URLError, ValueError) as error:
            last_error = type(error).__name__
        time.sleep(1)
    raise TimeoutError("Gateway and both workers did not become ready: " + last_error)


def _stop_process(process, *, sig=signal.SIGTERM, timeout=PROCESS_STOP_TIMEOUT_SECONDS):
    if process is None:
        return {"status": "already_stopped"}
    if process.poll() is not None:
        return {"status": "already_stopped", "returncode": process.returncode}
    signal_sent = False
    try:
        os.killpg(process.pid, sig)
        signal_sent = True
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
        return {"status": "forced", "returncode": process.returncode}
    result = {"status": "stopped", "returncode": process.returncode}
    if signal_sent:
        result["requested_signal"] = int(sig)
    return result


def _clean_gpu_processes():
    output = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    return not any(line.strip() for line in output.splitlines())


def _cleanup_failed(public, owner, gpu_processes_clear):
    def failed(row, *, python_owner=False):
        if row is None:
            return False
        if row.get("status") in ("forced", "failed"):
            return True
        if row.get("returncode") in (None, 0):
            return False
        # Uvicorn re-raises a captured signal after graceful shutdown. Only
        # accept the signal this runner actually sent to a running Python
        # owner; Rust errors and pre-existing owner exits remain failures.
        expected_signal_exit = (
            python_owner
            and row.get("status") == "stopped"
            and row.get("requested_signal") in (signal.SIGTERM, signal.SIGINT)
            and row.get("returncode") == -row["requested_signal"]
        )
        return not expected_signal_exit

    return not gpu_processes_clear or failed(public) or failed(owner, python_owner=True)


class StartupCleanupError(RuntimeError):
    def __init__(self, cleanup):
        super().__init__("Gateway startup cleanup failed.")
        self.cleanup = cleanup


def _start_arm(implementation, config_path, token):
    socket_dir = Path("/tmp") / ("inference-control-" + uuid.uuid4().hex)
    socket_path = socket_dir / "control.sock"
    socket_dir.mkdir(mode=0o700)
    socket_dir.chmod(0o700)
    environment = os.environ.copy()
    environment.update(
        {
            "MULTI_GPU_CONFIG": str(config_path),
            "MULTI_GPU_MODE": "local",
            "INFERENCE_API_TOKEN": token,
            "ROUTING_BACKEND": "python",
            "INFERENCE_VALIDATION_FAIL_FAST_STARTUP": "1",
        }
    )
    environment.pop("INFERENCE_CONTROL_SOCKET", None)
    config_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    revisions = {row["id"]: row["revision"] for row in config_data["models"].values()}
    worker_tokens = {}
    expected_workers = {}
    for worker in config_data["workers"]:
        worker_tokens[worker["service_token_env"]] = secrets.token_urlsafe(32)
        expected_workers[worker["id"]] = {
            **worker,
            "revision": revisions[worker["model"]],
        }
    environment.update(worker_tokens)
    control_enabled = implementation == "rust"
    if control_enabled:
        environment["INFERENCE_CONTROL_SOCKET"] = str(socket_path)
    owner = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.model_router:create_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--workers",
            "1",
            "--no-access-log",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    public = None
    try:
        _wait_ready("http://127.0.0.1:8000", token, owner, expected_workers)
        if control_enabled:
            deadline = time.monotonic() + 30
            while not socket_path.exists() and time.monotonic() < deadline:
                if owner.poll() is not None:
                    raise RuntimeError("Python control owner exited during startup.")
                time.sleep(0.1)
            if not socket_path.exists():
                raise TimeoutError("Python lifecycle control socket was not created.")
            public = subprocess.Popen(
                [
                    str(RUST_BINARY),
                    "--config",
                    str(config_path),
                    "--control-socket",
                    str(socket_path),
                    "--bind",
                    "127.0.0.1:8001",
                ],
                cwd=PROJECT_ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            _wait_ready(
                "http://127.0.0.1:8001",
                token,
                public,
                expected_workers,
                require_revision=False,
            )
            endpoint = "http://127.0.0.1:8001"
        else:
            endpoint = "http://127.0.0.1:8000"
        return {
            "owner": owner,
            "public": public,
            "endpoint": endpoint,
            "socket_dir": socket_dir,
            "worker_token_env_names": sorted(worker_tokens),
        }
    except BaseException as error:
        cleanup = _stop_arm(
            {"public": public, "owner": owner, "socket_dir": socket_dir},
            owner_sig=signal.SIGINT,
        )
        if cleanup["status"] == "failed":
            raise StartupCleanupError(cleanup) from error
        raise


def _stop_arm(stack, *, owner_sig=signal.SIGTERM):
    result = {"public": None, "owner": None}
    for name, process, sig in (
        ("public", stack.get("public"), signal.SIGINT),
        ("owner", stack.get("owner"), owner_sig),
    ):
        if name == "owner" or process is not None:
            try:
                result[name] = _stop_process(process, sig=sig)
            except BaseException as error:
                result[name] = {"status": "failed", "error_type": type(error).__name__}
    try:
        socket_dir = stack["socket_dir"]
        socket_dir.unlink(
            missing_ok=True
        ) if socket_dir.is_symlink() else shutil.rmtree(socket_dir, ignore_errors=True)
    except BaseException as error:
        result["socket_error_type"] = type(error).__name__
    try:
        result["gpu_processes_clear"] = _clean_gpu_processes()
    except BaseException as error:
        result["gpu_processes_clear"] = False
        result["gpu_check_error_type"] = type(error).__name__
    result["status"] = (
        "failed"
        if _cleanup_failed(
            result["public"], result["owner"], result["gpu_processes_clear"]
        )
        or "socket_error_type" in result
        else "complete"
    )
    return result


def _run_replay(
    implementation, pair, trace_path, config_path, run_dir, token, source_commit
):
    output = Path(run_dir) / f"{implementation}-pair-{pair}.jsonl"
    manifest = Path(run_dir) / f"{implementation}-runtime.json"
    _write_json(manifest, _runtime_manifest(implementation, _gpu_devices()))
    command = [
        sys.executable,
        "-m",
        "benchmarks.workload_generator",
        "replay",
        "--trace",
        str(trace_path),
        "--endpoint",
        "ENDPOINT_PLACEHOLDER",
        "--output",
        str(output),
        "--implementation",
        implementation,
        "--pair-number",
        str(pair),
        "--config",
        str(config_path),
        "--source-commit",
        source_commit,
        "--server-runtime-manifest",
        str(manifest),
        "--max-inflight",
        "64",
        "--max-connections",
        "64",
        "--time-scale",
        "1",
        "--drain-timeout",
        "180",
    ]
    if implementation == "rust":
        command.extend(["--rust-binary", str(RUST_BINARY)])
    return output, command


def _run_comparison(source_commit):
    os.umask(0o077)
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    run_dir = RESULT_ROOT / run_id
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    run_dir.chmod(0o700)
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "allocation": {
            "gpu": "T4:2",
            "cpu": 4,
            "memory_mib": 8192,
            "maximum_runtime_seconds": APP_TIMEOUT_SECONDS,
        },
        "arms": [],
        "cleanup": {"status": "in_progress"},
    }
    trace_path = run_dir / "mixed-15min-seed42.jsonl"
    try:
        if not RUST_BINARY.is_file():
            raise RuntimeError(
                "Release Rust gateway binary was not built into the Modal image."
            )
        from modal_hf_cache import verify_manifest

        verify_manifest(HF_ROOT)
        devices = _gpu_devices()
        config_path, config_digest = _render_config(run_dir, devices)
        summary.update(
            {"observed_devices": devices, "serving_config_sha256": config_digest}
        )
        trace_command = [
            sys.executable,
            "-m",
            "benchmarks.workload_generator",
            "generate",
            "--scenario",
            str(PROJECT_ROOT / "configs/workloads/mixed_15min.json"),
            "--output",
            str(trace_path),
        ]
        subprocess.run(
            trace_command,
            cwd=PROJECT_ROOT,
            check=True,
            timeout=300,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        trace_path.chmod(0o600)
        trace_path.with_suffix(".meta.json").chmod(0o600)
        summary["trace"] = {
            "path": trace_path.name,
            "sha256": _sha256_file(trace_path),
            "metadata_sha256": _sha256_file(trace_path.with_suffix(".meta.json")),
        }
        api_token = secrets.token_urlsafe(32)
        deadline = time.monotonic() + APP_TIMEOUT_SECONDS - 120
        for implementation, pair in ARM_ORDER:
            if time.monotonic() >= deadline:
                summary["status"] = "incomplete"
                summary["incomplete_reason"] = "allocation_deadline_before_next_arm"
                break
            arm = {
                "implementation": implementation,
                "pair_number": pair,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "status": "running",
            }
            stack = None
            try:
                stack = _start_arm(implementation, config_path, api_token)
                arm["endpoint"] = stack["endpoint"]
                output, command = _run_replay(
                    implementation,
                    pair,
                    trace_path,
                    config_path,
                    run_dir,
                    api_token,
                    source_commit,
                )
                command[command.index("ENDPOINT_PLACEHOLDER")] = stack["endpoint"]
                child_env = {
                    **os.environ,
                    "INFERENCE_API_TOKEN": api_token,
                    "ROUTING_BACKEND": "python",
                }
                process = subprocess.run(
                    command,
                    cwd=PROJECT_ROOT,
                    env=child_env,
                    check=False,
                    timeout=ARM_TIMEOUT_SECONDS,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                arm["replay_exit_code"] = process.returncode
                arm["result_file"] = output.name
                run_meta_path = output.with_suffix(".run.json")
                run_meta = (
                    json.loads(run_meta_path.read_text(encoding="utf-8"))
                    if run_meta_path.exists()
                    else {}
                )
                arm["status"] = (
                    "complete" if run_meta.get("complete") is True else "incomplete"
                )
                if arm["status"] == "incomplete":
                    arm["incomplete_reason"] = run_meta.get(
                        "incomplete_reason", "run_metadata_missing_or_incomplete"
                    )
            except BaseException as error:
                arm["status"] = "failed"
                arm["error_type"] = type(error).__name__
                arm["error"] = (
                    "Replay arm failed; inspect partial result files and run metadata."
                )
                summary["status"] = "incomplete"
                summary.setdefault("incomplete_reasons", []).append(
                    f"{implementation}_pair_{pair}_failed"
                )
                if isinstance(error, StartupCleanupError):
                    arm["cleanup"] = error.cleanup
                    summary["incomplete_reasons"].append("arm_cleanup_failed")
            finally:
                if stack is not None:
                    try:
                        arm["cleanup"] = _stop_arm(stack)
                    except BaseException as error:
                        arm["cleanup"] = {
                            "status": "failed",
                            "error_type": type(error).__name__,
                        }
                    if arm["cleanup"]["status"] == "failed":
                        summary["status"] = "incomplete"
                        summary.setdefault("incomplete_reasons", []).append(
                            "arm_cleanup_failed"
                        )
                arm["finished_at"] = datetime.now(timezone.utc).isoformat()
                summary["arms"].append(arm)
                _write_json(run_dir / "summary-v1.json", summary)
            if (
                arm["status"] == "failed"
                or arm.get("cleanup", {}).get("status") == "failed"
            ):
                break
        result_files = [
            run_dir / f"{side}-pair-{pair}.jsonl"
            for side, pair in (
                ("python", 1),
                ("python", 2),
                ("python", 3),
                ("rust", 1),
                ("rust", 2),
                ("rust", 3),
            )
        ]
        if all(
            path.exists() and path.with_suffix(".run.json").exists()
            for path in result_files
        ):
            compare_path = run_dir / "python-vs-rust.json"
            compare_command = [
                sys.executable,
                "-m",
                "benchmarks.workload_generator.gateway_compare",
                "--trace",
                str(trace_path),
                "--python",
                *[str(run_dir / f"python-pair-{pair}.jsonl") for pair in (1, 2, 3)],
                "--rust",
                *[str(run_dir / f"rust-pair-{pair}.jsonl") for pair in (1, 2, 3)],
                "--output",
                str(compare_path),
            ]
            compared = subprocess.run(
                compare_command,
                cwd=PROJECT_ROOT,
                check=False,
                timeout=120,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            summary["comparison"] = {
                "path": compare_path.name,
                "exit_code": compared.returncode,
                "output": compared.stdout[-4096:],
            }
            summary["status"] = (
                "completed"
                if compared.returncode == 0
                and summary["status"] == "running"
                and all(arm["status"] == "complete" for arm in summary["arms"])
                else "incomplete"
            )
        elif summary["status"] == "running":
            summary["status"] = "incomplete"
            summary["incomplete_reason"] = "one_or_more_replay_arms_missing"
    except BaseException as error:
        summary["status"] = "failed"
        summary["error_type"] = type(error).__name__
        summary["error"] = "Modal comparison failed before all arms completed."
    finally:
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            gpu_processes_clear = _clean_gpu_processes()
        except (OSError, subprocess.SubprocessError):
            gpu_processes_clear = False
        summary["cleanup"] = {
            "status": (
                "gpu_processes_remain"
                if not gpu_processes_clear
                else "arm_cleanup_failed"
                if any(
                    arm.get("cleanup", {}).get("status") == "failed"
                    for arm in summary["arms"]
                )
                else "complete"
            )
        }
        if not gpu_processes_clear and summary["status"] == "completed":
            summary["status"] = "incomplete"
            summary["incomplete_reason"] = "gpu_processes_remain_after_cleanup"
        _write_json(run_dir / "summary-v1.json", summary)
    return {
        "run_id": run_id,
        "status": summary["status"],
        "result_volume": RESULT_VOLUME_NAME,
        "volume_path": f"gateway-benchmarks/{run_id}",
        "arms_completed": sum(
            arm.get("status") == "complete" for arm in summary["arms"]
        ),
        "comparison": summary.get("comparison"),
    }


def benchmark(source_commit: str, approval: str):
    if approval != "RUN-T4-COMPARISON":
        raise ValueError("Comparison not approved.")
    sandbox = modal.Sandbox.create(
        "python",
        "-c",
        "import json, sys; from modal_gateway_benchmark import _run_comparison; "
        "print(json.dumps(_run_comparison(sys.argv[1])))",
        source_commit,
        app=app,
        image=image,
        gpu="T4:2",
        cpu=4,
        memory=8192,
        timeout=APP_TIMEOUT_SECONDS + 58,
        volumes={
            "/opt/huggingface": cache_volume,
            "/opt/validation-runs": result_volume,
        },
    )
    try:
        output = sandbox.stdout.read()
        sandbox.wait()
        if sandbox.poll() != 0:
            raise RuntimeError(
                "Comparison Sandbox failed; inspect its logs and result Volume."
            )
        return json.loads(output)
    finally:
        # Modal persists mounted Volumes in the background and at Sandbox
        # shutdown. Await that shutdown before returning the evidence path.
        # Volume.commit() requires a mounted container and cannot run here.
        sandbox.terminate(wait=True)


@app.local_entrypoint()
def main():
    print("This run allocates T4:2, 4 CPU, and 8 GiB RAM for up to 3 hours.")
    print(
        "It performs six 15-minute measured replays plus startup, warmups, and cleanup."
    )
    print("Review Modal workspace budget and current rates before continuing.")
    approval = input("Type RUN-T4-COMPARISON to approve this exact allocation: ")
    if approval != "RUN-T4-COMPARISON":
        raise SystemExit("Comparison not started.")
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    )
    if status.strip():
        raise SystemExit(
            "Refusing to benchmark a dirty source tree. Commit or remove local changes first."
        )
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    print(json.dumps(benchmark(source_commit, approval), indent=2, sort_keys=True))
