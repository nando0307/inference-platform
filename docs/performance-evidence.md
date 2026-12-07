# Performance evidence index

## Python and Rust gateway comparison implementation status - 2026-12-06

| Field | Status |
|---|---|
| Implementation status | Comparison tooling and a one-allocation Modal runner are implemented on `feat/rust-gateway-benchmarks`; Python remains the default. The Modal runner requires an explicit local allocation phrase. The latest operator run completed Python pair 1; cleanup exit classification stopped the remaining five arms (see incomplete-run record below). |
| Automated acceptance status | Previously verified benchmark, replay, and CPU gateway fixture suite: 48 tests and 88 subtests. Current Modal-launcher follow-up: all 22 runner tests (including real Uvicorn HTTP shutdown regression), targeted Ruff, Rust tests, formatting, Clippy, and the CPU gateway fixture passed locally. Exact final-head CI is pending. |
| Verified source commit | Prior verified commit `37c8adab883b953b6d3285a2c0aeab4145fa3af7`; Modal-runner changes are pending final pipeline verification. |
| PR | [#29](https://github.com/nando0307/inference-platform/pull/29), open for review |
| GPU validation status | The latest T4:2 run completed one Python replay; the Rust arms and full six-arm comparison remain unvalidated |
| Performance measurement status | One Python T4 arm is recorded as partial evidence; a matched Python/Rust T4 comparison remains unavailable |

The focused suite ran against the prior exact pushed commit in a disposable
checkout after repairing the test runner environment. This follow-up adds
CPU-only checks for Modal's pre-allocation gate, GPU UUID mapping, and exact
serving-config rendering. The local CPU fixture exercises both gateway HTTP
paths. The separate live deployment and T4 comparison remain untested; this is
not a hardware-validation pass.

The benchmark rejects invalid JSON/SSE completions as successful throughput,
observes the complete trace window including drain, preserves incomplete and
client-limited evidence, and reports descriptive matched-pair deltas without a
winner rule. The CPU fixture deliberately injects latency and a worker failure
to verify that the report detects both. It does not measure vLLM, GPU behavior,
capacity, or a performance winner. The operator procedure and metric definitions
are in [the gateway comparison guide](rust-gateway-benchmarks.md).


### Failed Modal setup attempt, 2026-12-07 UTC

Source `643a4cde47c32d02835e3e5a7db5e9ca187eca99`, run
`20261207T021315Z-69bc9350`, app `ap-rkhA2PG0nZCUHAQUNQaqx1`.
The image and release Rust binary built, cached-model checks and two observed
Tesla T4 identities succeeded, and the trace was generated. A container-side
SDK Volume commit raised `AuthError` before the first replay arm. The persisted
summary records `status=failed`, zero arms, and `cleanup.status=complete`.
A read-only provider check confirmed the app stopped with zero tasks and no
active containers. This provides no inference performance measurement.

The summary was recovered from Volume `inference-two-gpu-validation-evidence`,
path `gateway-benchmarks/20261207T021315Z-69bc9350/summary-v1.json`.
Sandbox-mounted Volumes use provider background commits and a final commit at
shutdown. The repaired launcher awaits `terminate(wait=True)` and makes no
container-only `Volume.commit()` call on the operator host. Persistence follows
[Modal's documented Sandbox behavior](https://modal.com/docs/guide/sandbox-files);
this repair is covered by CPU boundary tests, with a full GPU rerun pending.

### Incomplete comparison after Python pair 1, 2026-12-07 UTC

Source `d1bac1e6322470e7427e9e31295a95178b7c11fb`, run
`20261207T031120Z-6197a8b9`, app `ap-J0strAXIDLmOxgUU7kyB0K`.
Placement A used two observed Tesla T4s and the seed-42 mixed 15-minute trace.
Python pair 1 completed its full 900-second observation window: 784 requests
were scheduled and submitted, with no client limiting or missing submissions.
Its run metadata reports `complete=true`, `client_limited=false`.
These are replay completeness statements, not a claim that all requests succeeded.
The owner was then deliberately stopped with SIGTERM and exited `-15`.
The runner incorrectly treated that signal exit as cleanup failure despite
`gpu_processes_clear=true`, and safely stopped before any Rust arm.
Overall status is `incomplete`, one arm complete, comparison absent. A provider
check confirmed no active containers. No Python/Rust speed comparison is available.

Evidence is retained on Volume `inference-two-gpu-validation-evidence` under
`gateway-benchmarks/20261207T031120Z-6197a8b9/`, including `summary-v1.json`,
`python-pair-1.jsonl`, `python-pair-1.run.json`, and `python-pair-1.summary.json`.
The shutdown repair is reproduced with real localhost Uvicorn HTTP processes:
a completed ASGI lifespan can be followed by re-raising the requested signal.
Only matching, runner-requested Python-owner signal exits are accepted;
forced stops, earlier crashes, Rust failures, and remaining GPU processes still
stop the sequence. All 22 runner tests and targeted Ruff passed locally before
pipeline validation; GPU verification of the repair is pending.

## Rust HTTP gateway and streaming implementation status - 2026-12-05

| Field | Status |
|---|---|
| Implementation status | JSON and validated incremental SSE paths implemented as an opt-in Rust HTTP gateway; Python remains the default |
| Automated acceptance status | Parser tests and Python lifecycle/Rust server/controlled-worker subprocess acceptance pass locally; final Linux CI pending |
| Verified commit | Pending final pushed-head verification |
| PR | Pending publication |
| GPU validation status | Not run; the tests use controlled CPU HTTP workers |
| Performance measurement status | Not measured; this work makes no performance or production-readiness claim |

The local acceptance completes real non-streaming requests to both configured
models and validates streaming through the same listener and Python lifecycle
service. It proves text arrives before worker terminal events, success terminal
frames wait for Python's completion acknowledgement, and malformed post-text
output yields a sanitized error without `[DONE]` while ownership remains until
proven retirement. It also retains ownership after invalid JSON output and
releases unexecuted work after disconnect during preparation. See the
[operator and acceptance guide](rust-gateway-http.md). These CPU-fixture
results do not establish T4 compatibility or Rust-versus-Python speed.

## D low-rate calibration - 2026-12-04

Operator run `20261204T201004Z-5ab99832` completed both model sweeps and cleanup; provider confirmed app `ap-I0Ra2xQNzuy8JzYIbH1KQB` STOPPED. Two Tesla T4s were allocated; both workers shared GPU 0. Models were measured sequentially, not concurrently.

Base commit: `9f56c8324bacb4e9d7f6039840d3be754db3c97b`. Runner changes were uncommitted during execution. Executed source bundle SHA-256: `d51f811b611c85a93f63de890ad638d66391175a118bd359c81c6cf330f42a49`. Later repair commits are not hardware-validated by this run.

Python 3.12.3; torch 2.14.0+cu130; vLLM 0.33.0; CUDA 13.0. Image digest: `vllm/vllm-openai@sha256:91ee972ab751fb7180bc71c175865e36b091686600dca783d52b2511399810b3`.

Small model Qwen/Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`; large model Qwen/Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

Workload: fixed prompt `Reply with the word ready.`, maximum 32 output tokens (natural early termination allowed), temperature 0, top-p 1, three warmups per model, 30 seconds per offered rate, maximum four in flight and eight pending, request timeout 20 seconds, SLO 10 seconds. Warmups are excluded from the counts below.

| Model | Offered requests/s | Offered / completed | SLO goodput requests/s | Reported p95 latency ms |
|---|---:|---:|---:|---:|
| Small | 0.1 | 3 / 3 | 0.1 | 261.01 |
| Small | 0.2 | 6 / 6 | 0.2 | 268.38 |
| Small | 0.4 | 12 / 12 | 0.4 | 250.36 |
| Large | 0.1 | 3 / 3 | 0.1 | 147.53 |
| Large | 0.2 | 6 / 6 | 0.2 | 156.95 |
| Large | 0.4 | 12 / 12 | 0.4 | 181.39 |

Source: finalized local summary calibration log tails. Zero reported failures, rejections or generator drops. Both per-model raw JSON files were subsequently downloaded and inspected; each reports complete=true and the workload above. The table matches their summaries. Private copies are retained in the operator local results directory.

Artifacts: operator-local `two-gpu-validation-results/20261204T201004Z-5ab99832/summary-v1.json`; Modal Volume `inference-two-gpu-validation-evidence`, directory `20261204T201004Z-5ab99832/capacity-calibration/`, files `small.json` and `large.json`. Keep raw runtime artifacts private and owner-only. No credentials or detailed process identifiers belong in this index.

Limits: short, fixed-prompt, low-load experiment with 21 measured completions per model. The highest offered rate was 0.4 requests/s; saturation and maximum capacity were not found. Small samples limit percentile interpretation. This does not compare placements, mixed traffic, adaptive policies or Python versus Rust performance. Samples labeled during_calibration by this historical runner were taken after each sweep; they do not prove GPU activity during requests.

Earlier run `20261204T200020Z-ac429ff7` reported both calibrations complete but final status failed because protocol-only telemetry acceptance was applied. Preserve it as failed; do not relabel its outcome.

## D low-rate calibration on merged PR #23 - 2026-12-05

Operator run `20261205T010103Z-3fdd16bf` completed both sequential model sweeps. The local final summary reports `completed`, both `gateway_ready` and `both_model_calibrations` checks true, cleanup complete with no owned processes or GPU processes remaining, and Modal app `ap-ZNUIwjMApul4la9dqqktGt` confirmed `STOPPED`. The run used merged repository commit `02806b97b3944f55af8152fb6bc26e3280086532`; copied-source bundle SHA-256: `9fc6fb7f570fa40a40af2fad2d3a04444965d16b2b547349133958159f774b3a`.

Hardware/runtime: two Tesla T4 GPUs, four CPU cores, 8 GiB memory; both sequential model workers were placed on GPU 0 while GPU 1 remained idle. Python 3.12.3, torch 2.14.0+cu130, vLLM 0.33.0, CUDA 13.0, router backend `python`, image `vllm/vllm-openai@sha256:91ee972ab751fb7180bc71c175865e36b091686600dca783d52b2511399810b3`.

The workload and rate durations match the 2026-12-04 run above: fixed prompt, max 32 output tokens, temperature 0, top-p 1, three warmups per model, 30 seconds at each of 0.1/0.2/0.4 requests/s, four in-flight requests, eight pending, 20-second request timeout, and 10-second SLO. Model revisions were `7ae557604adf67be50417f59c2c2f167def9a775` (Qwen2.5-0.5B-Instruct) and `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Qwen3-1.7B).

| Model | Offered requests/s | Offered / completed | SLO goodput requests/s | Reported p95 latency ms |
|---|---:|---:|---:|---:|
| Small | 0.1 | 3 / 3 | 0.1 | 243.29 |
| Small | 0.2 | 6 / 6 | 0.2 | 195.16 |
| Small | 0.4 | 12 / 12 | 0.4 | 257.77 |
| Large | 0.1 | 3 / 3 | 0.1 | 146.70 |
| Large | 0.2 | 6 / 6 | 0.2 | 180.73 |
| Large | 0.4 | 12 / 12 | 0.4 | 146.36 |

Every measured request completed within the 10-second SLO; both raw files report `complete=true`, with zero rejections, failures, timeouts, or generator drops. The local summary's before-load, after-load-before-traffic, post-sweep, and after-cleanup GPU observations were present. Post-sweep samples are explicitly labeled `after_calibration`; they do not measure GPU utilization during traffic. Raw per-model JSON and logs are retained owner-only on Modal Volume `inference-two-gpu-validation-evidence/20261205T010103Z-3fdd16bf/capacity-calibration/`. The finalized local summary is `two-gpu-validation-results/20261205T010103Z-3fdd16bf/summary-v1.json`.

Limits: this is a successful live validation of the merged D calibration orchestration at low offered rates, not a saturation search or maximum-capacity result. Each percentile is based on only 3, 6, or 12 measured requests. Models ran sequentially, not concurrently. It does not validate adaptive placement, mixed-model contention, the live-placement adapter, or a Rust gateway. Actual billed cost was not measured from this run.

## Other evidence

- [Static A-D hardware runs](two-gpu-validation-results.md), with commit-specific limitations.
- [Continuous batching and cache experiments](../logs/practice.md), including observed T4 results and their boundaries.
- [CPU control-plane benchmarks](../rust-control-plane/README.md), excluding model execution and GPU time.
- [Selector crossing benchmarks](native-routing.md), with no demonstrated reason to change the default backend.

## Recovered D/B live-transition evidence - 2026-12-04

Private finalized summaries were recovered from the prior live-placement worktree and copied into the operator-local results directory with mode 0600. These are completed hardware experiments on commit `7852be0e92a1d8ab4adcfd597748676275241908`, source bundle `5333fe3d2ffd1e27d8c152518dbbfc58fc9dae0a3769f6604b3f91ad36b643ad`:

| Scenario | Run ID | Observed checks | Final state |
|---|---|---|---|
| D to B to D | `20261204T054137Z-eaa23503` | Added replica served; retained generations; restored D | completed, cleanup complete, provider stopped |
| Injected activation failure | `20261204T055933Z-64232732` | Compensation; retained generations; restored D | completed, cleanup complete, provider stopped |

The injected failure was a RuntimeError in post_readiness_activation for operation inject-add, explicitly selected by the operator. Child experiment records remain pending by design; the local parent summary confirms provider termination. These summaries establish the listed transition and compensation acceptance on that historical bundle. They do not validate later changes, interruption recovery beyond the recorded scenario, unattended adaptation, or adaptive goodput improvement. A fresh GPU run is not justified solely by previously missing documentation. Review raw artifacts and code differences before choosing additional acceptance experiments.
