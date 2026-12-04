"""Opt-in evidence from the initialized vLLM compute worker, independent of NVML PIDs."""

import ctypes
import json
import os
import tempfile
import uuid
from pathlib import Path


def process_start_ticks(pid):
    # comm can contain spaces and parentheses; fields after its final ')' begin at 3.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19])


def current_cuda_identity(driver=None):
    driver = driver or ctypes.CDLL("libcuda.so.1")
    count, device = ctypes.c_int(), ctypes.c_int()
    context = ctypes.c_void_p()
    raw_uuid = (ctypes.c_ubyte * 16)()
    calls = [
        ("cuCtxGetCurrent", [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(context)),
        ("cuDeviceGetCount", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(count)),
        ("cuCtxGetDevice", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(device)),
    ]
    for name, argtypes, argument in calls:
        fn = getattr(driver, name)
        fn.argtypes, fn.restype = argtypes, ctypes.c_int
        if fn(argument) != 0:
            raise RuntimeError(f"CUDA runtime evidence call failed: {name}")
        if name == "cuCtxGetCurrent" and not context.value:
            raise RuntimeError("CUDA runtime evidence requires an initialized context.")
    fn = driver.cuDeviceGetUuid
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
    fn.restype = ctypes.c_int
    if fn(ctypes.byref(raw_uuid), device) != 0:
        raise RuntimeError("CUDA runtime evidence UUID query failed.")
    return {"visible_device_count": count.value, "cuda_ordinal": device.value,
            "gpu_uuid": f"GPU-{uuid.UUID(bytes=bytes(raw_uuid))}"}


class RuntimeEvidenceExtension:
    def init_worker_extension(self):
        identity = current_cuda_identity()
        expected = os.environ["INFERENCE_GPU_EXPECTED_UUID"]
        if (identity["visible_device_count"] != 1 or identity["cuda_ordinal"] != 0
                or identity["gpu_uuid"] != expected):
            raise RuntimeError("Initialized worker CUDA device differs from its placement.")
        pid = os.getpid()
        record = {"schema_version": 1, "source": "vllm_initialized_cuda_context",
                  "worker_id": os.environ["INFERENCE_GPU_WORKER_ID"],
                  "model": self.model_config.model,
                  "revision": self.model_config.revision,
                  "nonce": os.environ["INFERENCE_GPU_EVIDENCE_NONCE"],
                  "pid": pid, "ppid": os.getppid(), "pgid": os.getpgrp(),
                  "start_ticks": process_start_ticks(pid), **identity}
        directory = Path(os.environ["INFERENCE_GPU_EVIDENCE_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as output:
                temporary = Path(output.name)
                json.dump(record, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, directory / f"{pid}.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _runtime_model_matches(observed_model, worker, revision):
    if observed_model == worker.model:
        return True
    if not isinstance(observed_model, str):
        return False
    try:
        from modal_hf_cache import HF_HOME, snapshot_path

        expected_path = snapshot_path(HF_HOME, worker.model, revision).resolve(strict=True)
        return Path(observed_model).resolve(strict=True) == expected_path
    except (OSError, RuntimeError, ValueError):
        return False


def runtime_evidence_diagnostics(record, worker, nonce, pgid):
    """Return bounded, non-secret comparison evidence for a rejected record."""
    from .vllm_engine import MODEL_SPECS

    expected = {"schema_version": 1, "source": "vllm_initialized_cuda_context",
                "worker_id": worker.id, "model": worker.model,
                "revision": MODEL_SPECS[worker.model]["revision"],
                "pgid": pgid, "visible_device_count": 1,
                "cuda_ordinal": 0, "gpu_uuid": worker.gpu_uuid}
    actual_keys = tuple(expected)
    observed = {key: record.get(key) for key in actual_keys} if isinstance(record, dict) else {}
    model_matches = isinstance(record, dict) and _runtime_model_matches(
        record.get("model"), worker, expected["revision"])
    # Normalize an exact, resolved cache snapshot back to its pinned model ID.
    # Do not persist arbitrary filesystem paths or Modal volume identifiers.
    observed["model"] = worker.model if model_matches else "<unrecognized>"
    mismatches = [key for key, value in expected.items()
                  if type(observed.get(key)) is not type(value) or observed.get(key) != value]
    # Deliberately omit the per-run nonce and all arbitrary record fields.
    return {"worker": worker.id, "mismatched_fields": mismatches,
            "expected": expected, "observed": observed,
            "nonce_matches": isinstance(record, dict) and
            type(record.get("nonce")) is str and record.get("nonce") == nonce}


def verify_runtime_evidence(directory, worker, nonce, pgid, process_rows):
    paths = list(Path(directory).glob("*.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Worker {worker.id} requires exactly one runtime GPU evidence record.")
    path = paths[0]
    if path.stat().st_size > 4096:
        raise RuntimeError("Runtime GPU evidence record is oversized.")
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise RuntimeError("Runtime GPU evidence record must contain a JSON object.")
    diagnostics = runtime_evidence_diagnostics(record, worker, nonce, pgid)
    required = {"schema_version": 1, "source": "vllm_initialized_cuda_context",
                "worker_id": worker.id,
                "revision": diagnostics["expected"]["revision"],
                "nonce": nonce, "pgid": pgid, "visible_device_count": 1,
                "cuda_ordinal": 0, "gpu_uuid": worker.gpu_uuid}
    fields = list(diagnostics["mismatched_fields"])
    revision = diagnostics["expected"]["revision"]
    if not _runtime_model_matches(record.get("model"), worker, revision):
        fields.append("model")
    for key, value in required.items():
        if type(record.get(key)) is not type(value) or record.get(key) != value:
            if key not in fields:
                fields.append(key)
    if fields:
        raise RuntimeError(
            f"Worker {worker.id} runtime GPU identity conflicts with placement "
            f"(fields: {', '.join(fields) or 'unknown'}).")
    by_pid = {row["pid"]: row for row in process_rows}
    pid = record.get("pid")
    if type(pid) is not int or pid <= 1 or pid not in by_pid:
        raise RuntimeError("Runtime GPU evidence process is absent.")
    row = by_pid[pid]
    if (row["pgid"] != pgid or row["ppid"] != record.get("ppid")
            or type(record.get("start_ticks")) is not int
            or record["start_ticks"] != process_start_ticks(pid)):
        raise RuntimeError("Runtime GPU evidence process identity is stale or foreign.")
    seen = set()
    current = pid
    while current != pgid:
        if current in seen or current not in by_pid or by_pid[current]["pgid"] != pgid:
            raise RuntimeError("Runtime GPU evidence is not an owned worker descendant.")
        seen.add(current)
        current = by_pid[current]["ppid"]
    if pgid not in by_pid or by_pid[pgid]["pgid"] != pgid:
        raise RuntimeError("Runtime GPU evidence worker leader is absent.")
    return record
