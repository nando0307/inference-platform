"""Pinned, offline, single-resident vLLM process ownership for the opt-in router."""

import asyncio
import hashlib
import os
import re
import signal
import socket
import subprocess
import threading
from collections import deque
from importlib.metadata import version
from time import perf_counter, sleep

LOW_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
HIGH_MODEL = "Qwen/Qwen3-1.7B"
MODEL_SPECS = {
    LOW_MODEL: {"revision": "7ae557604adf67be50417f59c2c2f167def9a775", "thinking": False},
    HIGH_MODEL: {"revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "thinking": False},
}
ENGINE_VERSION = "0.33.0"
STARTUP_LOG_BYTES = 16_384


def stop_process_group(process, *, terminate_seconds=10, kill_seconds=5):
    """Reap the leader and wait for its entire group, including surviving descendants."""
    started = perf_counter()
    cleanup = {"stopped": False, "forced": False, "error": None}

    def group_exists():
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    try:
        for sig, seconds in ((signal.SIGTERM, terminate_seconds), (signal.SIGKILL, kill_seconds)):
            if not group_exists():
                cleanup["stopped"] = True
                break
            if sig == signal.SIGKILL:
                cleanup["forced"] = True
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            deadline = perf_counter() + seconds
            while group_exists() and perf_counter() < deadline:
                sleep(min(0.05, max(0, deadline - perf_counter())))
        cleanup["stopped"] = not group_exists()
        if not cleanup["stopped"]:
            cleanup["error"] = "Process group remained after SIGTERM and SIGKILL."
    except (Exception, KeyboardInterrupt) as error:
        cleanup["error"] = f"{type(error).__name__}: {error}"
    cleanup.update(returncode=process.poll(), elapsed_ms=(perf_counter() - started) * 1000)
    return cleanup


class VLLMEngine:
    """The router owns admission; this object owns one private engine process group."""

    def __init__(self, *, port=8001, startup_timeout=360, worker=None,
                 credential_env_names=()):
        if worker is None:
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("Engine port must be in 1..65535.")
            self.port = port
            self.startup_timeout = startup_timeout
            self.base_url = f"http://127.0.0.1:{port}"
        else:
            from urllib.parse import urlsplit
            endpoint = urlsplit(worker.endpoint)
            if endpoint.scheme != "http" or not endpoint.port:
                raise ValueError("Worker endpoint must be HTTP with an explicit port.")
            self.port = endpoint.port
            self.startup_timeout = worker.startup_timeout_s
            self.base_url = worker.endpoint.rstrip("/")
        if not 0 < self.startup_timeout <= 360:
            raise ValueError("Startup timeout must be in (0, 360].")
        self.worker = worker
        self.credential_env_names = frozenset(credential_env_names)
        self.model = None
        self.process = None
        self.on_spawn = None
        self.events = deque(maxlen=256)
        self.metadata = {}
        self._startup_log = bytearray()
        self._startup_log_lock = threading.Lock()
        self._log_thread = None
        self._tokenizers = {}
        self._tokenizer_lock = asyncio.Lock()
        self._stop_lock = asyncio.Lock()

    def _event(self, event, **fields):
        row = {"event": event, "at": perf_counter(), **fields}
        self.events.append(row)
        return row

    def is_alive(self):
        return self.process is not None and self.process.poll() is None

    async def prepare(self, model_id, messages, max_tokens):
        if model_id not in MODEL_SPECS:
            raise ValueError("Unsupported model.")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 512:
            raise ValueError("Output limit must be in 1..512.")

        def prepare_cached():
            from transformers import AutoTokenizer, GenerationConfig
            from .inference import ContextLimitError

            if model_id not in self._tokenizers:
                revision = MODEL_SPECS[model_id]["revision"]
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, revision=revision, local_files_only=True,
                )
                config = GenerationConfig.from_pretrained(
                    model_id, revision=revision, local_files_only=True,
                )
                eos = config.eos_token_id
                eos = [eos] if type(eos) is int else list(eos or [])
                if not eos or any(type(token) is not int or token < 0 for token in eos):
                    raise ValueError("The pinned checkpoint must provide valid EOS IDs.")
                self._tokenizers[model_id] = tokenizer, sorted(eos)
            tokenizer, eos = self._tokenizers[model_id]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            ids = tokenizer(formatted, add_special_tokens=False)["input_ids"]
            if len(ids) + max_tokens > 2048:
                raise ContextLimitError("Formatted prompt plus output limit exceeds 2048 tokens.")
            return {
                "prompt_tokens": len(ids), "prompt_token_ids": ids,
                "formatted_prompt_sha256": hashlib.sha256(formatted.encode()).hexdigest(),
                "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                "eos_token_ids": eos,
            }

        async with self._tokenizer_lock:
            return await asyncio.to_thread(prepare_cached)

    async def start(self, model_id, *, runtime_evidence=None):
        if model_id not in MODEL_SPECS:
            raise ValueError("Unsupported model.")
        if self.worker is not None and self.worker.model != model_id:
            raise ValueError("Worker model does not match its pinned configuration.")
        if self.process is not None:
            if self.model == model_id and self.is_alive():
                return
            raise RuntimeError("Stop the previous process group before loading a model.")
        started = perf_counter()
        self._event("load_started", model=model_id)
        try:
            import httpx
            import torch

            if version("vllm") != ENGINE_VERSION or not torch.cuda.is_available():
                raise RuntimeError("The pinned vLLM CUDA environment is required; no CPU fallback.")
            from urllib.parse import urlsplit
            endpoint_host = "127.0.0.1" if self.worker is None else urlsplit(self.worker.endpoint).hostname
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((endpoint_host, self.port))
            revision = MODEL_SPECS[model_id]["revision"]
            command = [
                "vllm", "serve", model_id,
                "--revision", revision, "--tokenizer-revision", revision,
                "--served-model-name", model_id,
                "--host", endpoint_host, "--port", str(self.port),
                "--dtype", "float16", "--kv-cache-dtype", "float16",
                "--max-model-len", "2048", "--max-num-seqs", "2",
                "--max-num-batched-tokens", "256",
                "--gpu-memory-utilization", str(self.worker.memory_utilization if self.worker else 0.5),
                "--enforce-eager", "--disable-prefix-caching", "--enable-chunked-prefill",
                "--no-async-scheduling", "--generation-config", "vllm",
                "--enable-request-id-headers",
            ]
            token = None
            child_env = os.environ.copy()
            if self.worker is not None:
                for name in self.credential_env_names | {"INFERENCE_API_TOKEN"}:
                    child_env.pop(name, None)
            child_env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                              "TOKENIZERS_PARALLELISM": "false", "VLLM_NO_USAGE_STATS": "1"})
            if self.worker is not None:
                for name in ("INFERENCE_GPU_EVIDENCE_DIR", "INFERENCE_GPU_EXPECTED_UUID",
                             "INFERENCE_GPU_WORKER_ID", "INFERENCE_GPU_EVIDENCE_NONCE"):
                    child_env.pop(name, None)
                token = os.environ.get(self.worker.service_token_env)
                if not token:
                    raise RuntimeError("Worker service credential is not configured.")
                child_env["VLLM_API_KEY"] = token
                child_env["CUDA_VISIBLE_DEVICES"] = self.worker.gpu_uuid
                evidence = runtime_evidence
                if evidence is None and os.environ.get("INFERENCE_GPU_EVIDENCE_ROOT"):
                    from pathlib import Path
                    evidence = {
                        "directory": Path(os.environ["INFERENCE_GPU_EVIDENCE_ROOT"]) / self.worker.id,
                        "nonce": os.environ.get("INFERENCE_GPU_EVIDENCE_NONCE"),
                    }
                    if not evidence["nonce"]:
                        raise RuntimeError("GPU runtime evidence nonce is not configured.")
                if evidence is not None:
                    child_env.update({
                        "INFERENCE_GPU_EVIDENCE_DIR": str(evidence["directory"]),
                        "INFERENCE_GPU_EXPECTED_UUID": self.worker.gpu_uuid,
                        "INFERENCE_GPU_WORKER_ID": self.worker.id,
                        "INFERENCE_GPU_EVIDENCE_NONCE": evidence["nonce"],
                    })
                    command += ["--worker-extension-cls",
                                "src.gpu_runtime_evidence.RuntimeEvidenceExtension"]
            if model_id == HIGH_MODEL:
                command += [
                    "--reasoning-parser", "qwen3",
                    "--default-chat-template-kwargs", '{"enable_thinking": false}',
                ]
            self.metadata = {
                "model": model_id, "revision": revision, "tokenizer_revision": revision,
                "engine_version": ENGINE_VERSION, "launch_command": command,
                "declared_dtype": "float16", "declared_kv_cache_dtype": "float16",
                "context_limit": 2048, "max_num_seqs": 2, "thinking": False,
                "gpu": torch.cuda.get_device_name(0) if self.worker is None else None,
                "cuda_version": torch.version.cuda,
                "configured_physical_gpu_uuid": self.worker.gpu_uuid if self.worker else None,
                "process_local_cuda_device": 0 if self.worker else None,
                "package_versions": {name: version(name) for name in (
                    "torch", "transformers", "tokenizers", "vllm", "httpx",
                )},
            }
            popen_options = {"start_new_session": True, "env": child_env}
            capture_logs = self.worker is not None and os.environ.get("INFERENCE_WORKER_STARTUP_LOGS")
            if capture_logs:
                popen_options.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.process = subprocess.Popen(command, **popen_options)
            if capture_logs:
                self._log_thread = threading.Thread(target=self._drain_startup_log,
                                                    args=(self.process.stdout,), daemon=True)
                self._log_thread.start()
            if self.on_spawn is not None:
                self.on_spawn(self.process)
            auth = {"authorization": f"Bearer {token}"} if token else {}
            async with asyncio.timeout(max(0.001, self.startup_timeout - (perf_counter() - started))):
                async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                    while True:
                        if not self.is_alive():
                            raise RuntimeError(f"Engine exited before readiness: {self.process.returncode}.")
                        try:
                            health = await client.get(self.base_url + "/health", headers=auth)
                            if health.status_code == 200:
                                models = await client.get(self.base_url + "/v1/models", headers=auth)
                                models.raise_for_status()
                                if [item["id"] for item in models.json()["data"]] != [model_id]:
                                    raise RuntimeError("Ready engine reports the wrong served model.")
                                break
                        except httpx.TransportError:
                            pass
                        await asyncio.sleep(0.1)
            self.model = model_id
            self.metadata["startup_ms"] = (perf_counter() - started) * 1000
            self._event("load_ready", model=model_id, pid=self.process.pid,
                        startup_ms=self.metadata["startup_ms"])
        except BaseException as error:
            self._event("load_failed", model=model_id, exception_type=type(error).__name__)
            if os.environ.get("INFERENCE_VALIDATION_FAIL_FAST_STARTUP") != "1":
                await asyncio.shield(self.stop())
            raise

    async def stop(self):
        async with self._stop_lock:
            if self.process is None:
                self.model = None
                return
            process, model = self.process, self.model
            self._event("unload_started", model=model, pid=process.pid)
            cleanup = await asyncio.to_thread(stop_process_group, process)
            self.metadata["cleanup"] = cleanup
            self._event("unload_finished", model=model, pid=process.pid, **cleanup)
            if self._log_thread is not None:
                self._log_thread.join(timeout=1)
                self._log_thread = None
            if cleanup["stopped"]:
                self.process = None
                self.model = None
            if not cleanup["stopped"] or cleanup["forced"] or cleanup["error"]:
                raise RuntimeError("Engine process group did not stop cleanly.")

    def startup_log(self):
        with self._startup_log_lock:
            return self._startup_log.decode("utf-8", errors="replace")

    def _drain_startup_log(self, pipe):
        while True:
            line = pipe.readline(STARTUP_LOG_BYTES + 1)
            if not line:
                return
            if len(line) > STARTUP_LOG_BYTES:
                while line and not line.endswith(b"\n"):
                    line = pipe.readline(STARTUP_LOG_BYTES + 1)
                continue
            text = line.decode("utf-8", errors="replace")
            text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", text)
            text = re.sub(r"(?i)(token|secret|password|api[-_]?key)([=: ]+)[^\s,;]+",
                          r"\1\2[REDACTED]", text)
            text = re.sub(r"(?i)(--?(?:api[-_]key|token|secret|password)(?:=|\s+))\S+",
                          r"\1[REDACTED]", text)
            encoded = text.encode("utf-8")[-STARTUP_LOG_BYTES:]
            with self._startup_log_lock:
                self._startup_log.extend(encoded)
                del self._startup_log[:-STARTUP_LOG_BYTES]
