# Performance evidence index

## Adaptive placement benchmark implementation - awaiting review - 2026-12-13

| Field | Status |
|---|---|
| Implementation status | Implemented on `feat/adaptive-placement-benchmarks`; adds fixed-hysteresis queue/occupancy policy, one-arm HTTP runner, and separate matched-placement comparator. |
| Automated acceptance status | Focused policy, comparator, Modal gate, real-TCP CPU runner, and 154 affected regression tests passed. Full discovery ran 694 tests with 49 skipped and one environment error because Modal was absent from the repository virtualenv; that exact test passed under the installed system Python. |
| Verified commit | Pending final review and commit. |
| PR | Not yet opened; this feature will be delivered as a separate unmerged PR. |
| GPU validation status | Not run. No T4 allocation has been started for this benchmark. |
| Performance measurement status | Unmeasured. CPU fixtures validate the gateway/control/evidence path only. |

## Live placement T4 acceptance - merged implementation - 2026-12-12

| Field | Status |
|---|---|
| Implementation status | Live D/B placement acceptance runner and drain-continuity repair are merged; Python remains the lifecycle and worker owner. |
| Automated acceptance status | CPU-only real-TCP acceptance passed; required GitHub checks `tests` and `native-routing` passed on PR #34. |
| Verified source commit | `a86de6f43b27a3b8dee81e0f6fc1fc58e6c75391` |
| PR | [#32](https://github.com/nando0307/inference-platform/pull/32) implementation and [#34](https://github.com/nando0307/inference-platform/pull/34) drain-continuity repair, both merged. |
| GPU validation status | Both separately approved scenarios completed on the verified source commit with all required checks true, committed evidence, complete cleanup, and confirmed Modal app termination. |
| Performance measurement status | No performance benchmark was run. These runs validate D/B transition and compensation behavior on T4, not throughput, latency improvement, adaptive policy quality, or production readiness. |

The operator ran both scenarios from the same source commit and copied-source
bundle SHA-256 `732ea878f0c36fb69bc8dea66f7085279c77c553c05666b8bb86f26d82690099`.
Each allocation observed two Tesla T4 devices. The configured model revisions
were Qwen2.5-0.5B-Instruct `7ae557604adf67be50417f59c2c2f167def9a775` and
Qwen3-1.7B `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; runtime versions were
Python 3.12.3, Modal 1.6.3, torch 2.14.0+cu130, Transformers 5.20.2, and vLLM
0.33.0. The two allocations used distinct observed T4 UUID pairs. Config
digests are recorded separately per run and differ between runs; no credentials
or raw request/process records are published.

| Scenario | Run ID / Modal app | Config B SHA-256 | Config D SHA-256 | Acceptance result |
|---|---|---|---|---|
| D to B to D round-trip | `20261212T231714Z-e1efe40a` / `ap-lOHGcp9M9f319qSOp8TZP8` | `3b978f52f8c247e55d4e8f86362ca55e82cee72a1537195e8f4fda5cc1ecbc12` | `5bbdd67ec2c80f34ce46f03dc3a9f3b5204f8537cee06ce313556f3368629c62` | All 17 required checks true, including `added_replica_served`, `drain_overlap_completed`, `B_to_D_large_continuity`, restored D, and cleanup. |
| Injected activation failure and compensation | `20261212T234458Z-48323c0e` / `ap-99iUAtgUWpcOWKoWeGGltF` | `c4f9dec3cebcde405a6ed3150834b25d31234fdc84ac8ac6a968c3bc7839f459` | `b17d94ff5191969b94458b7c31bc563e41af9b536ffa6f03cf61c34d42892438` | All 15 required checks true, including failure injected after readiness, both-model compensation continuity, executor and journal rollback, fresh D, and no service by the added replica. |

Both finalized summaries are retained privately in Modal Volume
`inference-two-gpu-validation-evidence` and in the operator-local
`two-gpu-validation-results/` directory with owner-only run directories and
summary files. In both runs, cleanup found no remaining worker process groups,
GPU compute processes, lifecycle pins, or quarantined workers. The UUID and
process ancestry observations are in the private summaries; Modal's recorded
device identity is not independent provider attestation. This evidence applies
only to the named source bundle and scenarios.

## Python and Rust gateway comparison implementation status - 2026-12-07

| Field | Status |
|---|---|
| Implementation status | Comparison tooling and the one-allocation Modal runner are implemented on `feat/rust-gateway-benchmarks`; Python remains the default. The runner requires explicit operator approval for the exact allocation. |
| Automated acceptance status | Benchmark/replay and CPU gateway fixture suites passed; the Modal launcher follow-up passed 22 runner tests (including real Uvicorn HTTP shutdown regression), targeted Ruff, Rust tests, formatting, and Clippy. PR checks passed at the verified source head before the operator's hardware run. |
| Verified source commit | `d7aab74d549be431181d003b1d2e36dd2295ef9a` |
| PR | [#29](https://github.com/nando0307/inference-platform/pull/29), merged |
| GPU validation status | Operator-run comparison completed all six replay arms on two observed Tesla T4 devices; process cleanup and GPU-clear checks passed. Device identity was supplied and checked by the replay runner, not independently queried from the GPU host. |
| Performance measurement status | Matched Python/Rust measurements are available below. Results vary by pair and do not establish a consistent winner or production performance guarantee. |

The focused suite ran against the prior exact pushed commit in a disposable
checkout after repairing the test runner environment. This follow-up adds
CPU-only checks for Modal's pre-allocation gate, GPU UUID mapping, and exact
serving-config rendering. The local CPU fixture exercises both gateway HTTP
paths. This CPU acceptance alone is gateway/control-path evidence, not hardware
validation. The later operator-run T4 comparison is recorded below.

## Capacity calibration runner correctness maintenance - merged 2026-12-08

| Field | Status |
|---|---|
| Implementation status | Merged. The calibration client validates complete chat-completion JSON identity, choices, finish reason, and usage before counting success. It uses scheduled-arrival SLO timing and preserves interrupted runs as owner-only partial artifacts. The shared validator and D artifact assessor reject malformed, unhashable finish reasons as invalid samples instead of crashing a worker. |
| Automated acceptance status | Independent review and targeted regression tests passed, including localhost HTTP cases for malformed completions and drain-window accounting. Documentation and lint passed. Required GitHub CI checks `tests` and `native-routing` passed on the reviewed PR head. |
| Verified source commit | Squash merge `dd76789bf6023f9b37367dc23655042456c493e0`; required checks ran on PR head `1e52a15ed97f8ec2215b5739e668203b2c5ccc4d` |
| PR | [#30](https://github.com/nando0307/inference-platform/pull/30), merged |
| GPU validation status | No new GPU validation run was performed for this maintenance; the historical D evidence above is unchanged. |
| Performance measurement status | No new performance measurements were performed. This maintenance corrects evidence validity and collection, not inference speed. |

The CLI's `complete` field means the planned samples and observation windows
were collected. `calibration_passed` is a separate acceptance result requiring
every warmup and measured request to validate successfully, with no rejection,
failure, timeout, or generator drop. The D Modal runner accepts only schema-v2
artifacts matching its fixed profile and all 21 successful measured requests
per model. Diagnostic artifacts with invalid samples remain available but do
not pass D calibration.

The benchmark rejects invalid JSON/SSE completions as successful throughput,
observes the complete trace window including drain, preserves incomplete and
client-limited evidence, and reports descriptive matched-pair deltas without a
winner rule. The CPU fixture deliberately injects latency and a worker failure
to verify that the report detects both. It does not measure vLLM, GPU behavior,
capacity, or a performance winner. The operator procedure and metric definitions
are in [the gateway comparison guide](rust-gateway-benchmarks.md).

## Python and Rust gateway comparison - completed T4 run - 2026-12-07

The operator completed the documented three-pair comparison on Modal. Run
`20261207T035858Z-00aa5071`, app `ap-OqodfJpUVrY8D8HpUOjP4U`, completed all six
900-second replay windows in the prescribed order: Python/Rust, Rust/Python,
Python/Rust. Each replay had a 720-second offered-traffic phase and 180-second
drain. The matched comparator exited 0 with `comparison_eligible=true` and no
eligibility reasons. Every arm reported complete replay results; cleanup marked
all child processes stopped and GPU processes clear. The Modal app completed
normally.

| Evidence identity | Observed value |
|---|---|
| Source commit | `d7aab74d549be431181d003b1d2e36dd2295ef9a` |
| Trace SHA-256 | `2ceee0d76e49bf6db2647247d2c75eee830f64b331bf27661915c8d4fd66b34a` |
| Trace metadata SHA-256 | `f9ccb5e37954e4ec4aaa652c4d1777263ccc46d98cfd006bada59f672c0ddc7f` |
| Serving config SHA-256 | `d775982abc7b9443535f78ded5f1614167c0b7098228119621031da41e2b5ccd` |
| Hardware | Two operator-identified Tesla T4s, UUIDs `GPU-c0f6552b-f308-4f97-8e64-2926d0129ad0` and `GPU-dd1028ac-8b1e-5c15-7b9c-4d0150457c38` |
| Result artifacts | Modal Volume `inference-two-gpu-validation-evidence`, `gateway-benchmarks/20261207T035858Z-00aa5071/` (`summary-v1.json`, six JSONL/run/summary arm artifacts, and `python-vs-rust.json`) |

The shipped gateway service deadlines differed: Python was configured for 180
seconds and Rust for 120 seconds. The comparison records this difference. For
the workload-wide `all` group, the per-pair results were:

| Pair | Python success / rejected | Rust success / rejected | Completion p50 Python -> Rust | 10s goodput Python -> Rust | Median per-request output tokens/s Python -> Rust |
|---|---:|---:|---:|---:|---:|
| 1 | 616 / 168 | 624 / 160 | 2869.6 -> 2684.8 ms | 0.836 -> 0.853 req/s | 32.17 -> 34.41 |
| 2 | 618 / 166 | 604 / 180 | 2797.4 -> 2925.3 ms | 0.842 -> 0.814 req/s | 32.99 -> 30.67 |
| 3 | 622 / 162 | 625 / 159 | 2725.3 -> 2649.7 ms | 0.847 -> 0.851 req/s | 34.15 -> 34.50 |

Across the three arms per implementation, successful counts were Python 1,856
and Rust 1,853; rejections were 496 and 499. There were no recorded errors,
invalid results, timeouts, missing requests, or client omissions in the
workload-wide group. Pair 1 and pair 3 had lower Rust workload-wide p50
completion latency; pair 2 had higher Rust latency. This one trace therefore
shows mixed pair-level results, not a consistent speedup. The comparison file
contains per-phase/model and JSON/SSE splits, percentile sample counts, and
other measurements; consult it before drawing narrower conclusions.

Configured model revisions and placement are recorded in the arm run files.
The device UUIDs were supplied by the operator and checked by the runner
against the configured list; they are not independent GPU-host attestation.
These results apply to this trace, configuration, runtime, and one T4:2
allocation only. They are not a saturation test or production guarantee.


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
[Modal's documented Sandbox behavior](https://modal.com/docs/guide/sandbox-files).
The repaired runner was later exercised in the completed six-arm run below.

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
pipeline validation. The expected Python-owner SIGTERM cleanup path was later
verified during the six-arm run below; the Rust-owner cleanup paths also
completed with cleared GPU processes.

## Rust HTTP gateway and streaming implementation status - 2026-12-05

| Field | Status |
|---|---|
| Implementation status | JSON and validated incremental SSE paths merged as an opt-in Rust HTTP gateway; Python remains the default |
| Automated acceptance status | Parser tests and Python lifecycle/Rust server/controlled-worker subprocess acceptance passed; merged in PRs #27 and #28 |
| Verified commits | PR #27: `bbed6be92f28c953140066036183655a744f7228`; PR #28: `7819bd2abf38d225b2cc93c4fb1ca4e313516b48` |
| PRs | [#27](https://github.com/nando0307/inference-platform/pull/27) and [#28](https://github.com/nando0307/inference-platform/pull/28), merged |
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
