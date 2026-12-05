# Inference Platform

A learning project for running and measuring local LLM inference. It includes a CPU FastAPI service, streaming and bounded request handling, and opt-in experiments for batching, vLLM, routing, and GPU placement. Experimental results are evidence for specific runs—not production SLOs or general performance claims.

## Quick start

Requires Python 3.12. Install the pinned direct dependencies and run one local worker:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --workers 1
```

The app loads `Qwen/Qwen2.5-0.5B-Instruct` on CPU in float32 at startup. Model files must be available in the Hugging Face cache or downloadable; startup fails if loading fails. Keep one worker and do not use reload mode when checking model lifetime.

Check liveness and readiness:

```bash
curl -i http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
```

Chat completions use `POST /v1/chat/completions` (OpenAI-compatible request/streaming format). The local service is loopback-bound and unauthenticated by default. For a less-trusted network, set `INFERENCE_API_TOKEN`; never expose credentials in source control or command history. See [API implementation](src/api.py) for request details.

Run the CPU test suite with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Project guides

- [Request routing](docs/request-routing.md): static worker policies, admission behavior, and CPU-only simulation.
- [Gateway control protocol](docs/gateway-control-protocol.md): Python/Rust ownership contract; see the [control integration guide](docs/gateway-control-integration.md) and [Rust HTTP gateway guide](docs/rust-gateway-http.md).
- [Local worker lifecycle recovery](docs/worker-lifecycle-recovery.md): GPU ownership locks, restart recovery, and cleanup behavior.
- [Adaptive placement](docs/adaptive-placement.md): placement planning and its constraints.
- [Live placement adapter](docs/live-placement-adapter.md): experimental operator-controlled D/B transitions and validation limits.
- [Workload generator](docs/workload-generator.md): reproducible workload generation.
- [Modal T4 lab operator guide](docs/modal-t4-lab.md): pinned one-T4 validation workflow.
- [Two-GPU Modal validation](docs/two-gpu-validation.md): prepare and review a bounded A-D two-T4 validation run.
- [Results summary](logs/results-summary.md): scoped experiment results and caveats.
- [Learning log](logs/practice.md) and [roadmap](plan.md): detailed history and remaining learning work.

For locally managed workers, the gateway keeps native admission in `MultiWorkerManager.submit()` and pins each admitted lease to its worker generation before preparation. Dispatch requires lifecycle authorization; confirmed completion releases the pin, while an uncertain dispatched request (including a disconnect) requires generation retirement before its pin can clear. Shutdown retries track current cleanup separately from sticky prior failure evidence. See [local worker lifecycle recovery](docs/worker-lifecycle-recovery.md) for deployment and recovery constraints; remote workers do not use local GPU lifecycle ownership.

## Optional GPU and multi-worker experiments

GPU, Modal, and multi-GPU commands can consume paid resources. Do not run them without explicit approval for the specific workload, hardware, and expected cost; check current provider pricing and budget first. The repo's CPU tests do not validate GPU memory, hardware performance, or co-resident placement. Checked-in static multi-GPU configurations contain placeholder device UUIDs; the [two-GPU validation runner](docs/two-gpu-validation.md) renders a run-specific config only after observing two distinct T4 UUIDs. Memory-utilization settings are not physical memory partitions; placement, recovery, and failover are limited and operator-controlled. Follow the [one-T4 operator guide](docs/modal-t4-lab.md), [two-GPU validation guide](docs/two-gpu-validation.md), and [routing guide](docs/request-routing.md), not historical measurements in isolation.

## Optional native routing

The multi-worker gateway can opt into a stateless Rust selector with
`ROUTING_BACKEND=rust`; Python remains the default and owns admission and worker
lifecycle. See [build, validation and rollback instructions](docs/native-routing.md).

## Engineering status and evidence

- [Standing delivery mandate](docs/engineering-mandate.md)
- [Performance evidence and calibration results](docs/performance-evidence.md)
