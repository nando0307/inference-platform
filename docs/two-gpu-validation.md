# Two-GPU static serving validation

This runner prepares reproducible evidence for one static placement per invocation. **A, B, C, and D have successful operator-run two-T4 hardware evidence**, reviewed on 2026-12-03. See [the hardware run record](two-gpu-validation-results.md) for exact commits, run IDs, and limits. Publication and PR checks remain separate from hardware validation.

## Path and limits

`modal_two_gpu_validation.py` reuses the digest-pinned vLLM 0.33.0 image and verified Hugging Face Volume v2 cache used by `modal_t4_lab.py`. It never populates or downloads the cache. Before serving it checks that both immutable model and tokenizer revisions are present and that FastAPI, Uvicorn, HTTPX, Pydantic, and vLLM import in the pinned image. It does not install `requirements.txt`, which could replace the image's CUDA/PyTorch stack. The full repository source is copied into the image, and `modal_hf_cache` is explicitly added as local Python source so the remote function can import it; the actual gateway is `src.model_router:create_app` running in one Uvicorn process, with the Python router backend fixed for this milestone. Gateway and worker endpoints bind only to loopback.

Each invocation accepts exactly one of A, B, C, or D, requests `T4:2` on one host, four CPU cores, 8 GiB RAM, max one container, no retries, a 900-second application deadline, and a 958-second provider timeout. Worker startup remains capped at 360 seconds and every startup poll shares the application deadline. A timeout or missing observation cannot be counted as a pass. The image copies the full repository with explicit generated/cache exclusions, and the run summary records a deterministic hash of those same copied files. After the hardware function returns, the local entrypoint stops the ephemeral Modal App and observes its `STOPPED` lifecycle state. The remote Modal Volume checkpoint remains `pending` because Volume writes do not provide compare-and-swap or same-file write fencing. Only when all required checks and cleanup pass, provider shutdown is confirmed as `STOPPED`, and an atomic local summary write finishes within the bounded finalization deadline can the local summary be marked `completed`; it is written to `two-gpu-validation-results/<run_id>/summary-v1.json` under the command's current working directory. Unconfirmed or late outcomes remain pending/incomplete, and the remote checkpoint is never a completed marker. Do not treat a run as hardware evidence until reviewed real-run evidence is produced. If the measured workload needs a longer approved envelope, revise the estimate and get approval before changing these bounds.

A run-specific config is rendered from the checked-in template only after the runner observes two distinct T4 UUIDs. Config validation checks the static topology and pinned model revisions. Each engine uses the existing `CUDA_VISIBLE_DEVICES` UUID binding in `VLLMEngine`. The runner records raw `nvidia-smi` compute observations before traffic. Provider PIDs can be aliased (for example, both GPUs reported as PID 1 inside Modal), so those rows alone cannot identify a local worker. An opt-in vLLM 0.33.0 worker extension runs after device initialization in the compute worker and queries the current CUDA context's physical UUID through the CUDA Driver API. Each worker must see exactly one device at ordinal zero with its configured physical UUID. Atomic evidence includes the worker/model/revision, launch nonce, local PID/PPID/PGID, and Linux process start ticks. vLLM can resolve a model ID to the absolute path of its local Hugging Face snapshot; the runner accepts that form only when it resolves to the exact pinned model and revision in the verified cache. Before traffic, the runner rejects missing, duplicate, stale, foreign, or conflicting records and verifies that the live process belongs to the expected worker's descendant tree. Correlatable provider rows are checked for conflicts; uncorrelatable provider PIDs remain labeled unavailable and are never counted as owned local PIDs. Local process-group termination, GPU observations after cleanup, and provider shutdown confirmation remain separate requirements. The gateway lifecycle owns engine process groups and the runner independently verifies the gateway/protocol groups and remaining GPU compute processes.

The existing eight-case `benchmarks.multi_gpu_serving` protocol runs against loopback with interactive fault injection. During case 8, the runner uses locally collected worker process-group and GPU PID/UUID evidence to target the selected worker, without printing those identifiers. Type `STOP` only to authorize SIGTERM to that configured worker group. For B and C, readiness can remain HTTP 200 while the model is degraded, so the protocol waits for the selected worker to become unavailable in `/metrics`. At the final handoff, type `STOP-GATEWAY` to signal the runner-owned gateway group. The runner then verifies the actual gateway exit code, all engine groups, descendants, and GPU process list. The protocol writes a running checkpoint after each case, so failures retain completed-case rows. The final artifact retains lifecycle checks.

## Interactive stdin check

Modal remote functions do not receive terminal input unless the function attaches to the interactive session. The probe calls `modal.interact()` and requests no GPU. Run it before any full placement command:

```bash
modal run -i modal_two_gpu_validation.py --probe-interactive-stdin
```

It should display a prompt and return `interactive_stdin_verified` after Enter. If it fails, stop here. Do not run the placement protocol. The probe is a 60-second CPU-only remote invocation; its estimated compute charge is about $0.00023 using the dated rates below. It has not been run as part of implementation.

## D placement capacity calibration

The optional calibration mode starts the same verified D gateway and measures both configured models sequentially before cleanup. It uses 0.1, 0.2, and 0.4 requests/s for 30 seconds per rate, three warmups, four in-flight requests, eight pending requests, a 20-second request timeout, and a 10-second SLO. Each model receives 21 scheduled measurements after its three warmups. This is an initial bounded profile, not a capacity or production SLO claim. The application budget is 900 seconds, including a reserved cleanup window.

After reviewing current rates, workspace budget, cache state, and the exact allocation packet printed by the command, run:

```bash
modal run -i modal_two_gpu_validation.py --placement D --calibrate-capacity
```

Type `RUN-CALIBRATION` only to approve that specific two-T4 allocation. The runner verifies gateway readiness and worker/GPU identity before measurement; the calibrator repeats placement and worker identity checks around each rate step. The finalized local summary is written under `two-gpu-validation-results/<run_id>/summary-v1.json`; per-model owner-only calibration JSON and logs are retained on the result Volume. A complete artifact means every scheduled sample and full measurement window was observed, including failed, rejected, or dropped requests. The separate `calibration_passed` flag requires three validated warmups and all 21 measured requests to be valid successful completions, with zero failures, rejections, timeouts, or generator drops. The CLI exits zero when it collected the complete configured observation window, even if `calibration_passed` is false; use that flag to determine calibration acceptance. The Modal runner independently verifies the schema, model, exact serving-config digest, fixed profile, and each request row before it accepts a model sweep. If samples are invalid but collection completed, the child retains the diagnostic final JSON and the D run fails acceptance; if the child is interrupted, it retains `<model>.json.partial.json` with incomplete status and returns nonzero. The child receives a shorter total deadline so it can save completed samples before forced termination. A provider kill can still prevent persistence; missing artifacts remain unknown. GPU samples after each sweep are labeled `after_calibration` and do not establish active GPU utilization. Any failed/incomplete model run keeps available partial evidence, cleans up owned processes, and makes the overall run incomplete. The runner confirms provider termination before marking the local summary completed. This mode does not run fault injection or leave a serving endpoint available.

Per-step latency, SLO goodput, and output-token throughput use completions whose validated HTTP body reached normal EOF before the active measurement boundary. Completions arriving during drain remain in the artifact's total completion counts and have separate drain counts; they do not increase active-window goodput or output tokens per second.

## Per-command review checklist

Before each invocation, review the specific command and confirm all of these from the active Modal workspace:

- Workspace/profile and region are the intended ones, authentication succeeds, workspace budget and spend limits are understood, and there is no competing T4 run.
- The verified cache Volume already contains both exact revisions. The runner will fail closed if it does not; use the separately approved cache preparation workflow before a placement run.
- Verify the active workspace/profile budget and current provider rates. Compare the command's dated estimate below with image, volume, network, and other workspace charges, and have the exact stop command ready. A timeout is not a dollar cap.
- Review the requested resources and whether a full eight-case run fits the 900-second application budget. Confirm cleanup and container handoff before another placement.
- Approve the exact command for exactly one placement. The order is A, D, B, C; review D before authorizing B/C because they share its GPU 0 co-residency.

## Paid-run command and cost packet

Rates checked 2026-12-02: T4 $0.000164/GPU-second, CPU $0.0000131/core-second, and memory $0.00000222/GiB-second. These estimates multiply the configured timeout by requested resources and are compute estimates, not hard workspace spend caps.

| Run separately, in order | Exact command | Timeout basis | Estimated compute maximum |
|---|---|---:|---:|
| Interactive stdin probe | `modal run -i modal_two_gpu_validation.py --probe-interactive-stdin` | 60 seconds; 0.25 CPU core, 0.25 GiB RAM | $0.0002298 (about $0.00023) |
| Placement A | `modal run -i modal_two_gpu_validation.py --placement A` | 958 seconds; 2 T4s, 4 CPU cores, 8 GiB RAM | $0.38143728 (about $0.382) |
| Placement D | `modal run -i modal_two_gpu_validation.py --placement D` | 958 seconds; 2 T4s, 4 CPU cores, 8 GiB RAM | $0.38143728 (about $0.382) |
| Placement B | `modal run -i modal_two_gpu_validation.py --placement B` | 958 seconds; 2 T4s, 4 CPU cores, 8 GiB RAM | $0.38143728 (about $0.382) |
| Placement C | `modal run -i modal_two_gpu_validation.py --placement C` | 958 seconds; 2 T4s, 4 CPU cores, 8 GiB RAM | $0.38143728 (about $0.382) |

For one probe and one invocation of each placement, the estimated requested-resource compute exposure is about $1.526 total. Do not batch these commands: review and run at most one at a time, confirm cleanup before the next, and review D before authorizing B/C. The runner normally stops its ephemeral App and verifies `STOPPED` itself. Do not use `--detach`.

Before every invocation, confirm the active Modal workspace/profile, available workspace budget and spend limits, region, and current rates. The rates above are a dated estimate and must be rechecked; actual billing rules may differ. Estimates exclude image transfer/build, network egress, cache and result Volume storage, taxes, plan-specific charges, and any other workspace charges. Provider scheduling and charges can also exceed the function timeout; this estimate is not a hard spending cap.

If runner cleanup fails, first identify the exact app created by that run in the active workspace. The emergency fallback is:

```bash
modal app stop --yes inference-two-gpu-validation
```

This stops the named app and its running containers. Confirm the app name/identity matches the intended run before issuing it; do not use it to stop another invocation. The runner normally stops and verifies its own ephemeral App, so use this only when that cleanup path fails.

See the official Modal [GPU](https://modal.com/docs/guide/gpu), [timeout](https://modal.com/docs/guide/timeouts), [Volumes](https://modal.com/docs/guide/volumes), [pricing](https://modal.com/pricing), [budget](https://modal.com/docs/guide/budgets), and [app CLI](https://modal.com/docs/reference/cli/app) references; verify them again before approval. Reviewed hardware evidence and its commit limits are recorded in [the run record](two-gpu-validation-results.md).

## Local verification before spending

Run the CPU suite and lint before a paid retry. The new runtime verifier is covered by fake CUDA driver boundary tests, missing/stale/wrong-device/foreign-process rejection, the exact provider PID 1 regression, readiness, and failure checkpoint tests. A local Linux subprocess check verifies real `/proc` start identities. A CPU-only check against the cached pinned vLLM image exercises its actual post-device-init extension hook with a fake CUDA driver. These checks validate the integration shape; they do not establish actual GPU isolation or a successful A-D serving protocol. The current hardware status reflects the separately reviewed operator evidence in the run record.

The terminal prints the preflight, worker startup, and runtime ownership stages. A permanently unavailable worker fails immediately with its latest redacted metrics checkpointed before cleanup, rather than consuming the entire readiness wait.

Local workers on the same physical GPU initialize sequentially because vLLM profiles device-wide memory during startup. Workers on different GPUs can initialize concurrently. B, C, and D reserve 40% of the shared GPU for the small engine and 50% for the large engine, leaving 10% headroom. These are engine memory budgets, not hardware partitions; successful serving and isolation still require real placement evidence. The 360-second readiness deadline includes both startups on a shared GPU.

## Evidence and limits

Each run gets a unique directory on the `inference-two-gpu-validation-evidence` Modal Volume and a `summary-v1.json`. The summary includes status, timestamps, repository SHA when supplied, full copied-source bundle hash, selected config hash, environment/package metadata, model revisions, CUDA ordinal-to-UUID mapping, worker membership, per-case protocol rows, bounded sanitized gateway/protocol log tails, cleanup outcome, provider termination state, and remaining GPU process evidence. The protocol JSON is retained beside the summary. A caught exception writes `failed` or `incomplete` evidence before cleanup. A provider-level kill may interrupt the write; such a run has no complete evidence and remains incomplete. Evidence Volume storage may incur charges. Download and review raw artifacts before removing the Volume.

The summary records missing observations as unknown or absent; it does not infer results. Model identity, token throughput, latency, GPU utilization, and memory are descriptive for that run. Neither the runner nor these results claim an SLO improvement; hardware support is limited to the reviewed runs and commits in the run record. Mark a layout supported only when it passes the reviewed acceptance checks in the approved plan, with raw evidence linked.

| Layout | Placement | Hardware status |
|---|---|---|
| A | small-0 on GPU 0; large-1 on GPU 1 | Passed* |
| D | small-0 and large-0 on GPU 0; GPU 1 observed idle | Passed |
| B | small-0 and large-0 on GPU 0; small-1 on GPU 1 | Passed |
| C | small-0 and large-0 on GPU 0; large-1 on GPU 1 | Passed |

* A was tested on `bca3a2573e3881e55341368df5fa53de9a12d4ec`; B, C, and D were tested on `0f8787d161ea643f865d95bfdc4184ffb1ab4d60`. See the run record for the limitation that A predates the shared-GPU initialization fix.
