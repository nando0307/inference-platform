# Python and Rust gateway comparison

Status: comparison tooling is implemented as an opt-in benchmark. Python remains
the default gateway. The CPU fixture validates the benchmark path with controlled
workers. T4 performance has not been measured by this feature.

## What the comparison measures

The runner replays one immutable workload trace through the real HTTP listener
of each gateway. It validates each JSON or SSE response before marking the
request successful. A `200` response containing an error, wrong model or request
identity, invalid finish or usage, malformed JSON, incomplete SSE, or truncated
HTTP body is an error, not throughput.

The existing two-result command remains available as
`python -m benchmarks.workload_generator.compare`. The separate
`benchmarks.workload_generator.gateway_compare` command requires exactly three
Python results and three Rust results, paired by their recorded pair numbers.
The report is descriptive and has no winner field. Errors and rejections remain
in outcomes. Missing and partial results remain visible, set
`comparison_eligible` to false, and include a reason.

Each replay writes three owner-only files beside the requested result path:

| File | Contents |
|---|---|
| `*.jsonl` | One validated result row for every scheduled request, including failures and client-limit omissions |
| `*.summary.json` | Submission coverage and scheduling-delay summary |
| `*.run.json` | Implementation, pair, source commit, trace and metadata hashes, exact config digest, declared revisions, replay settings, runtime manifest, binary hash, readiness and metrics snapshots, worker identities, and completeness flags |

The bearer token is never written. Create an owner-only run directory before
writing traces and evidence. Trace prompts are included in the trace itself, so
keep the trace outside the repository as well.

Worker identities have separate provenance labels. `declared_from_serving_config`
comes from the exact config bytes. `reported_by_gateway_metrics` is what the
gateway metrics endpoint reported. Neither label independently attests the
physical device. Actual GPU identity and model revision remain operator/runtime
evidence, not a claim made by the replay client.

## Metric definitions

Each report group is split by pair, phase, model, and traffic kind (`combined`,
`json`, `sse`). The `all/all/all` group includes the overall combined result.
Every latency distribution includes its valid sample count and p50, p95, p99;
percentiles are `null` when there are no samples.

| Metric | Definition |
|---|---|
| Completion latency | Client request submission to validated, normally framed HTTP EOF |
| Offered latency | Scheduled arrival to validated HTTP EOF, using the replay time scale |
| First-text latency | Client submission to the first nonempty validated SSE content |
| Scheduling delay | Actual submission minus scheduled arrival |
| Per-request output tokens/s | Validated completion-token count divided by submission-to-EOF seconds |
| Active output tokens/s | Validated tokens completed before the active observation boundary divided by active-window seconds |
| 10-second SLO goodput | Valid successes completed within 10 seconds of scheduled arrival and strictly before the active-window boundary |
| Drain completions | Valid successes completed from the active boundary through the end of the declared zero-traffic drain |

The standard trace has 720 seconds of active traffic and a 180-second drain.
Completions during drain and after the declared observation window are separate
from active goodput. Errors are counted as outcomes but never as successful
latency, token, goodput, or throughput samples. Empty sample sets remain
unavailable instead of becoming zero.

The shipped timeout behavior is deliberately preserved: Python's configured
worker service deadline is 180 seconds; Rust's request service deadline is 120
seconds. The report records both. A timeout difference is a characteristic of
the shipped implementations and must be considered when interpreting results.

## Run the CPU fixture

Run this from the repository root with Python requirements, Cargo, and Rust
installed:

```sh
python3 -m unittest tests.test_gateway_cpu_comparison -v
```

The test builds the release Rust gateway and starts the actual Python and Rust
HTTP listeners sequentially against the repository's real Python lifecycle
manager and controlled CPU HTTP workers. Its deterministic trace has 8 requests
over a 10-second logical window, 4 JSON and 4 SSE requests, both configured
models, and a 1-second zero-traffic tail. It replays at `--time-scale 100` to
keep acceptance short. Before each replay, it waits for health/readiness and
validates 3 unmeasured warmups per model. The six arms use the required order:
Python/Rust, Rust/Python, Python/Rust. The Rust-side controlled worker adds
100 ms per request. Its lifecycle fixture rejects preparation for one
designated prompt before dispatch, creating one safe, observable failure without
leaving uncertain ownership behind.
Assertions confirm that the report detects both the latency delta and failure.
All raw files live in a mode-0700 temporary directory and are removed by the
test. This is a gateway/control-path check, not a speed result: its delay and
failure are deliberate, the workers do not run vLLM, and no GPU is used.

## Run the full comparison on Modal

The Modal runner keeps the Python lifecycle owner, both gateway implementations,
both vLLM workers, and the replay client inside one private `T4:2` container.
The gateways bind only to loopback. One container is necessary because the
comparison requires the same observed GPU UUIDs and exact serving-config bytes
for all six arms. Modal does not expose a public inference endpoint for this
runner.

The single allocation is capped at 3 hours, with 4 CPU cores and 8 GiB RAM.
The six measured replay windows alone take 90 minutes. Startup, six worker
warmups, cleanup, image build, and any outstanding-request drain take additional
time. Check current workspace credits and rates in Modal before proceeding. The
runner has retries disabled, requires the exact phrase `RUN-T4-COMPARISON`,
keeps evidence in the owner-only `inference-two-gpu-validation-evidence`
Volume, and cleans up each gateway stack before changing implementations. It
stops after an arm's cleanup fails. The runner records partial output if an arm
or the full comparison cannot finish.

Prerequisites:

- PR #29's benchmark code and this runner are present in the checkout.
- Modal CLI is installed, authenticated, and using the intended profile.
- The shared `inference-huggingface-cache` Volume has both pinned model
  snapshots and the verified manifest. Populate it with the existing approved
  cache workflow first if needed; this benchmark runner does not download
  models.
- Confirm the Modal workspace budget and current T4 rate before launch.

From a clean checkout of the benchmark branch, run:

```sh
modal profile current
git status --short --branch
modal run -i modal_gateway_benchmark.py
```

Review the printed allocation, time cap, credits, and current Modal rates. Type
`RUN-T4-COMPARISON` only when you authorize this exact `T4:2`, 4 CPU, 8 GiB,
up-to-3-hour allocation. Any other input cancels before the function starts.
The function builds the Rust release binary in the Modal image, verifies the
cached models and two observed T4 UUIDs, renders placement A with those exact
UUIDs, and generates one seed-42 trace. It then runs the fixed arm order:
Python pair 1, Rust pair 1, Rust pair 2, Python pair 2, Python pair 3, Rust
pair 3. Each arm uses the same config, trace, 64 in-flight limit, 64 client
connections, and 1x replay time scale. The replayer waits for health and
readiness, checks both workers, performs three unmeasured warmups per model,
records pre/post snapshots, and observes the full 900-second window.

The local entrypoint refuses to start from a dirty Git tree and records the
source commit in every arm. It starts the Python lifecycle service on loopback
for each arm. Python arms send traffic to port 8000; Rust arms start a fresh
control session and Rust gateway on port 8001 and send traffic there. The Python
owner is shut down after every arm so worker processes are stopped before the
next arm starts.

The function returns a run ID and result Volume path. Download all raw data,
snapshots, runtime manifests, summary, and comparison report with:

```sh
umask 077
mkdir -m 700 -p "$HOME/inference-gateway-benchmark-modal"
modal volume get inference-two-gpu-validation-evidence \
  "gateway-benchmarks/<RUN_ID>" \
  "$HOME/inference-gateway-benchmark-modal/<RUN_ID>"
```

Inspect `summary-v1.json` first. A complete run has six `complete` arms, clean
GPU-process checks after each arm, a `python-vs-rust.json` comparison, and
`status: completed`. The comparator's `comparison_eligible` field determines
whether all six artifacts satisfy matched-run requirements. An incomplete
report remains useful diagnostics but must not be read as a performance result.
Keep the downloaded directory private because the trace contains prompts.
Remove it when no longer needed. The report is descriptive: it does not declare
a winner, and this mixed-workload test is not a saturation test.

This Modal procedure is a separately authorized paid GPU run. Merely preparing
the runner, building it locally, or running the CPU fixture does not allocate a
GPU. No Modal allocation is started by CI or by the test suite.

## Later operator-started T4 comparison

This procedure is intentionally manual. It launches no Modal app and allocates
no paid GPU. Obtain separate explicit allocation approval before starting the
two-T4 host. Use an already approved Linux host with two Tesla T4s and placement
A. The same config bytes, Python/Rust source commit, worker runtime, trace, and
replay settings must be used in all six arms. Keep the Python and Rust gateways
sequential because they cannot own the Python worker lifecycle at the same
time.

### 1. Prepare the trace and evidence directory once

Run with the pinned workload-generator environment and locally available pinned
tokenizers:

```sh
umask 077
BENCH_RUN_DIR="$HOME/inference-gateway-benchmark-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -m 700 -p "$BENCH_RUN_DIR"
.venv/bin/python -m benchmarks.workload_generator validate \
  --scenario configs/workloads/mixed_15min.json
.venv/bin/python -m benchmarks.workload_generator generate \
  --scenario configs/workloads/mixed_15min.json \
  --output "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl"
chmod 600 "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" \
  "$BENCH_RUN_DIR/mixed-15min-seed42.meta.json"
cargo build --locked --release --manifest-path rust-gateway/Cargo.toml \
  --bin rust-gateway
```

The scenario fixes seed 42, two models, JSON/SSE traffic, 0-720 seconds of
offered traffic, and 720-900 seconds of zero-traffic drain. Generate once and
reuse that exact trace for every replay. Do not regenerate it between arms.
The run directory and all JSONL, metadata, and comparison outputs must remain
outside the repository with owner-only permissions.

### 2. Record runtime versions

On the same host/environment that runs the gateways and workers, create the
runtime manifests. The `worker` and `hardware` objects must be identical in
both files. Record actual installed versions; do not copy example versions from
another machine. The `gateway` object records the implementation-specific
gateway runtime. These files contain runtime/hardware identity only, never
credentials. The `hardware` object is an independent host observation, not the
serving config: copy the device UUID/name rows reported by `nvidia-smi` into
both manifests. The replay client verifies a `two-t4` observation against the
UUIDs in the exact serving config. For CPU fixtures, record
`{"kind":"cpu-fixture","devices":[]}`; do not treat that as GPU evidence.
Capture the host observation immediately before the first gateway arm with:

```sh
nvidia-smi --query-gpu=uuid,name --format=csv,noheader
```

There must be exactly two rows, both named `Tesla T4`. Put those exact UUIDs in
the serving config and both runtime manifests; keep the original command output
beside the owner-only run files as operator evidence.

```sh
.venv/bin/python - "$BENCH_RUN_DIR/python-runtime.json" <<'PY'
import importlib.metadata as metadata
import json
import sys
import torch

def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

hardware = {"kind": "two-t4", "devices": [
    {"uuid": "REPLACE_WITH_NVIDIA_SMI_UUID_0", "name": "Tesla T4"},
    {"uuid": "REPLACE_WITH_NVIDIA_SMI_UUID_1", "name": "Tesla T4"},
]}
worker = {"python": sys.version.split()[0], "torch": version("torch"),
          "vllm": version("vllm"), "cuda": torch.version.cuda}
gateway = {"python": sys.version.split()[0], "fastapi": version("fastapi"),
           "uvicorn": version("uvicorn")}
with open(sys.argv[1], "x", encoding="utf-8") as output:
    json.dump({"worker": worker, "hardware": hardware, "gateway": {"python": gateway}}, output, sort_keys=True)
    output.write("\n")
PY

.venv/bin/python - "$BENCH_RUN_DIR/rust-runtime.json" \
  "rust-gateway/target/release/rust-gateway" <<'PY'
import hashlib
import importlib.metadata as metadata
import json
import subprocess
import sys
import torch

def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

hardware = {"kind": "two-t4", "devices": [
    {"uuid": "REPLACE_WITH_NVIDIA_SMI_UUID_0", "name": "Tesla T4"},
    {"uuid": "REPLACE_WITH_NVIDIA_SMI_UUID_1", "name": "Tesla T4"},
]}
worker = {"python": sys.version.split()[0], "torch": version("torch"),
          "vllm": version("vllm"), "cuda": torch.version.cuda}
gateway = {"rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
           "release_binary_sha256": hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()}
with open(sys.argv[1], "x", encoding="utf-8") as output:
    json.dump({"worker": worker, "hardware": hardware, "gateway": {"rust": gateway}}, output, sort_keys=True)
    output.write("\n")
PY
chmod 600 "$BENCH_RUN_DIR/python-runtime.json" "$BENCH_RUN_DIR/rust-runtime.json"
```

### 3. Use the same local placement A config

Set the config path to the exact Linux placement A config supplied to the
Python worker manager and Rust gateway. Use actual verified device UUIDs and
the worker endpoints defined by that host. Do not use the repository's
placeholder UUIDs as live GPU evidence.

```sh
SERVING_CONFIG=/absolute/path/serving-a-live.json
sha256sum "$SERVING_CONFIG"
```

Do not edit this file until all six runs and their comparison are complete. The
run metadata captures its exact-byte SHA-256 and declared model revisions.

### 4. Replay each arm

Export the API token in the shell that runs the replayer if the public gateway
requires one. The runner reads it from `INFERENCE_API_TOKEN`, sends it only as
an HTTP authorization header, and never stores it. Keep the scenario's
`max_inflight=64`, `max_connections=64`, `time_scale=1`, client request timeout,
and drain timeout unchanged for every arm.

The replay command waits for `/health` and `/ready`, confirms that metrics show
every configured worker ready with its configured model identity and both trace
models ready, sends three unmeasured warmups per model, snapshots readiness
and metrics before and after the run, observes the full 900-second trace before
draining outstanding work, and requires zero worker active/queued ownership at
the final snapshot. Rust uncertain ownership must also be zero. Otherwise, it
labels the run incomplete with `ownership_not_drained`. It writes the run
metadata beside each JSONL result.

For each Python arm, start the Python gateway from
`docs/rust-gateway-http.md` with `INFERENCE_CONTROL_SOCKET` unset. For each Rust
arm, stop the Python HTTP gateway, then start a fresh Python lifecycle owner
with `MULTI_GPU_CONFIG` and an owner-only `INFERENCE_CONTROL_SOCKET`, followed
by the release Rust gateway from `docs/rust-gateway-http.md`. Confirm placement
A and both worker IDs in the selected gateway's `/metrics`.

Run and cleanly stop both the Rust gateway and Python lifecycle owner between
every switch. Never start the next implementation while the previous lifecycle
owner still holds workers. The command sequence below is the authoritative order:
Python/Rust, Rust/Python, Python/Rust.

After starting the selected stack and confirming its `/health`, `/ready`, and
`/metrics` state, run the exact replay command for that arm below. Set both
endpoint variables to the verified loopback listener addresses. Stop both
process stacks and confirm their exit before changing `ACTIVE_ENDPOINT` from
Python to Rust or back. Every command uses identical client limits and timeout
settings; only the implementation label, pair number, output path, and gateway
endpoint differ.

```sh
SOURCE_COMMIT=$(git rev-parse HEAD)
PYTHON_ENDPOINT=http://127.0.0.1:8000
RUST_ENDPOINT=http://127.0.0.1:8001

# Arm 1: Python, pair 1
.venv/bin/python -m benchmarks.workload_generator replay --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" --endpoint "$PYTHON_ENDPOINT" --output "$BENCH_RUN_DIR/python-pair-1.jsonl" --implementation python --pair-number 1 --config "$SERVING_CONFIG" --source-commit "$SOURCE_COMMIT" --server-runtime-manifest "$BENCH_RUN_DIR/python-runtime.json" --max-inflight 64 --max-connections 64 --time-scale 1 --drain-timeout 180
# Stop Python gateway and lifecycle stack. Verify both have exited.

# Arm 2: Rust, pair 1
.venv/bin/python -m benchmarks.workload_generator replay --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" --endpoint "$RUST_ENDPOINT" --output "$BENCH_RUN_DIR/rust-pair-1.jsonl" --implementation rust --pair-number 1 --config "$SERVING_CONFIG" --rust-binary rust-gateway/target/release/rust-gateway --source-commit "$SOURCE_COMMIT" --server-runtime-manifest "$BENCH_RUN_DIR/rust-runtime.json" --max-inflight 64 --max-connections 64 --time-scale 1 --drain-timeout 180
# Stop Rust gateway and lifecycle stack. Verify both have exited.

# Arm 3: Rust, pair 2
.venv/bin/python -m benchmarks.workload_generator replay --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" --endpoint "$RUST_ENDPOINT" --output "$BENCH_RUN_DIR/rust-pair-2.jsonl" --implementation rust --pair-number 2 --config "$SERVING_CONFIG" --rust-binary rust-gateway/target/release/rust-gateway --source-commit "$SOURCE_COMMIT" --server-runtime-manifest "$BENCH_RUN_DIR/rust-runtime.json" --max-inflight 64 --max-connections 64 --time-scale 1 --drain-timeout 180
# Stop Rust gateway and lifecycle stack. Verify both have exited.

# Arm 4: Python, pair 2
.venv/bin/python -m benchmarks.workload_generator replay --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" --endpoint "$PYTHON_ENDPOINT" --output "$BENCH_RUN_DIR/python-pair-2.jsonl" --implementation python --pair-number 2 --config "$SERVING_CONFIG" --source-commit "$SOURCE_COMMIT" --server-runtime-manifest "$BENCH_RUN_DIR/python-runtime.json" --max-inflight 64 --max-connections 64 --time-scale 1 --drain-timeout 180
# Stop Python gateway and lifecycle stack. Verify both have exited.

# Arm 5: Python, pair 3
.venv/bin/python -m benchmarks.workload_generator replay --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" --endpoint "$PYTHON_ENDPOINT" --output "$BENCH_RUN_DIR/python-pair-3.jsonl" --implementation python --pair-number 3 --config "$SERVING_CONFIG" --source-commit "$SOURCE_COMMIT" --server-runtime-manifest "$BENCH_RUN_DIR/python-runtime.json" --max-inflight 64 --max-connections 64 --time-scale 1 --drain-timeout 180
# Stop Python gateway and lifecycle stack. Verify both have exited.

# Arm 6: Rust, pair 3
.venv/bin/python -m benchmarks.workload_generator replay --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" --endpoint "$RUST_ENDPOINT" --output "$BENCH_RUN_DIR/rust-pair-3.jsonl" --implementation rust --pair-number 3 --config "$SERVING_CONFIG" --rust-binary rust-gateway/target/release/rust-gateway --source-commit "$SOURCE_COMMIT" --server-runtime-manifest "$BENCH_RUN_DIR/rust-runtime.json" --max-inflight 64 --max-connections 64 --time-scale 1 --drain-timeout 180
# Stop Rust gateway and lifecycle stack. Verify both have exited.
```

Create the matched-pair report only after all six sidecars exist:

```sh
.venv/bin/python -m benchmarks.workload_generator.gateway_compare \
  --trace "$BENCH_RUN_DIR/mixed-15min-seed42.jsonl" \
  --python "$BENCH_RUN_DIR/python-pair-1.jsonl" "$BENCH_RUN_DIR/python-pair-2.jsonl" "$BENCH_RUN_DIR/python-pair-3.jsonl" \
  --rust "$BENCH_RUN_DIR/rust-pair-1.jsonl" "$BENCH_RUN_DIR/rust-pair-2.jsonl" "$BENCH_RUN_DIR/rust-pair-3.jsonl" \
  --output "$BENCH_RUN_DIR/python-vs-rust.json"
```

These are 90 minutes of measured trace time (six 900-second replays), plus
warmups, startup, cleanup, and any outstanding request drain. Verify both
process stacks are stopped before leaving the host. `modal container list` is
not part of this procedure because it must not allocate Modal resources.

### 5. Comparison checks

The comparator checks all six runs against the same trace bytes and metadata,
source commit, exact serving-config digest, revisions, replay settings, worker
runtime manifest, reported worker hardware identities, three warmups per model,
and the required arm order. It requires a release Rust binary hash, complete
900-second observation, readiness snapshots, all scheduled request IDs, and no
client-limit omissions for `comparison_eligible: true`. It still reports
observed server errors, HTTP rejections, timeouts, missing samples, and partial
rows. If an input is incomplete or mismatched, the report is written with
`comparison_eligible: false` and reasons; the command exits with status 2.

Do not treat the six paired 15-minute runs as a saturation test or a maximum
capacity search. Do not declare a winner from this descriptive report alone.
The CPU fixture is not a substitute for the separately approved T4 experiment,
and the T4 experiment is not part of this PR.
