# Python and Rust gateway comparison

Status: comparison tooling is implemented as an opt-in benchmark. Python remains
the default gateway. The CPU fixture validates the benchmark path with controlled
workers. An operator-run matched T4 comparison is complete; descriptive results
and limitations are recorded in the [performance evidence index](performance-evidence.md#python-and-rust-gateway-comparison---completed-t4-run-2026-12-07).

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

## Operator-started T4 procedure

This is the fixed six-arm procedure for gateways started and cleaned up by the
operator. It does not launch Modal or allocate a GPU. Obtain separate approval
for the T4 allocation before starting. Set `PYTHON_URL` or `RUST_URL` to the
operator-started loopback/tunnel endpoint for the current arm; keep the exact
serving-config bytes, runtime manifest, source commit, and release binary the
same throughout. The manifest must contain runtime versions and observed
hardware evidence accepted by the replay client. Start one stack at a time,
wait for health/readiness and all configured workers, send three unmeasured
warmups per model, then stop it and verify cleanup before starting the next.

Run from the repository root in a private directory outside the checkout. The
scenario already declares seed 42, a 900-second duration, 720 seconds of offered
traffic, and a 180-second drain. Generate this trace once and reuse it for all
six arms:

```sh
umask 077
mkdir -m 700 -p "$HOME/inference-gateway-benchmark"
cd "$HOME/inference-gateway-benchmark"
REPO=/path/to/inference-platform
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
TRACE="$PWD/mixed-15min-seed42.jsonl"
CONFIG=/path/to/placement-a-serving-config.json
RUNTIME=/path/to/server-runtime-manifest.json
RUST_BINARY="$REPO/rust-gateway/target/release/rust-gateway"
SOURCE_COMMIT=$(git -C "$REPO" rev-parse HEAD)
python3 -m benchmarks.workload_generator.cli generate \
  --scenario "$REPO/configs/workloads/mixed_15min.json" --output "$TRACE"
```

Replace `/path/to/...` with the operator's actual paths. Each invocation below
runs after starting and checking the named implementation; export its endpoint
as `ENDPOINT`. Stop and verify cleanup between invocations. The ordering is
Python/Rust, Rust/Python, Python/Rust:

```bash
run_arm() {
  implementation=$1 pair=$2 output=$3
  extra=()
  if [ "$implementation" = rust ]; then extra=(--rust-binary "$RUST_BINARY"); fi
  python3 -m benchmarks.workload_generator.cli replay \
    --trace "$TRACE" --endpoint "$ENDPOINT" --output "$output.jsonl" \
    --implementation "$implementation" --pair-number "$pair" \
    --config "$CONFIG" --source-commit "$SOURCE_COMMIT" \
    --server-runtime-manifest "$RUNTIME" --max-inflight 64 \
    --max-connections 64 --time-scale 1 --drain-timeout 180 \
    "${extra[@]}"
}
run_arm python 1 python-pair-1
run_arm rust  1 rust-pair-1
run_arm rust  2 rust-pair-2
run_arm python 2 python-pair-2
run_arm python 3 python-pair-3
run_arm rust  3 rust-pair-3
python3 -m benchmarks.workload_generator.gateway_compare \
  --trace "$TRACE" \
  --python python-pair-1.jsonl python-pair-2.jsonl python-pair-3.jsonl \
  --rust rust-pair-1.jsonl rust-pair-2.jsonl rust-pair-3.jsonl \
  --output python-vs-rust.json
```

The `ENDPOINT` must point to the currently running gateway before each call.
The comparison emits diagnostic evidence even when a run is incomplete or
client-limited; check `comparison_eligible` before interpreting it. Keep the
trace and evidence private because trace prompts are included.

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
runner requires the exact phrase `RUN-T4-COMPARISON` before creating its
GPU Sandbox, keeps evidence in the owner-only
`inference-two-gpu-validation-evidence` Volume, and cleans up each gateway
stack before changing implementations. It
stops after an arm's cleanup fails. Uvicorn can re-raise the signal after its
graceful shutdown; the runner records the raw exit code and accepts a matching
SIGTERM/SIGINT exit only for the Python owner it deliberately signaled, with
no forced termination and no remaining GPU processes. Unexpected owner exits
and nonzero Rust exits still fail cleanup. The runner records partial output if an arm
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
up-to-3-hour allocation. Any other input cancels before the GPU Sandbox is created.
The Sandbox builds the Rust release binary in the Modal image, verifies the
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

The launcher waits for Sandbox shutdown before returning a run ID and result
Volume path. Modal automatically commits mounted Volumes in the background and
at shutdown; neither the uncredentialed Sandbox process nor the local launcher
calls the container-only `Volume.commit()` API. This also preserves partial
evidence from failed runs. It writes
`mixed-15min-seed42.jsonl` and its `.meta.json` trace metadata,
`python-pair-{1,2,3}.jsonl` and `rust-pair-{1,2,3}.jsonl` with each run's
`.summary.json` and `.run.json` sidecars, `summary-v1.json`, and
`python-vs-rust.json` when all six run artifacts exist. Download all raw data,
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
