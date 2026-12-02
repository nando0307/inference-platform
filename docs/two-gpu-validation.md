# Two-GPU static serving validation

This runner prepares reproducible evidence for one static placement per invocation. The implementation is shipped as **preparation complete; hardware pending**. No T4 allocation, model download, or paid Modal command was run while building it. Passing CPU checks does not establish that the pinned image, two-T4 allocation, model co-residency, or serving protocol works.

## Path and limits

`modal_two_gpu_validation.py` reuses the digest-pinned vLLM 0.33.0 image and verified Hugging Face Volume v2 cache used by `modal_t4_lab.py`. It never populates or downloads the cache. Before serving it checks that both immutable model and tokenizer revisions are present and that FastAPI, Uvicorn, HTTPX, Pydantic, and vLLM import in the pinned image. It does not install `requirements.txt`, which could replace the image's CUDA/PyTorch stack. The full repository source is copied into the image; the actual gateway is `src.model_router:create_app` running in one Uvicorn process, with the Python router backend fixed for this milestone. Gateway and worker endpoints bind only to loopback.

Each invocation accepts exactly one of A, B, C, or D, requests `T4:2` on one host, four CPU cores, 8 GiB RAM, max one container, no retries, a 900-second application deadline, and a 958-second provider timeout. Worker startup remains capped at 360 seconds and every startup poll shares the application deadline. A timeout or missing observation cannot be counted as a pass. The image copies the full repository with explicit generated/cache exclusions, and the run summary records a deterministic hash of those same copied files. After the hardware function returns, the local entrypoint stops the ephemeral Modal App, observes its `STOPPED` lifecycle state, and uploads the finalized summary. The volume summary is first persisted as pending. A separate completion marker is persisted as completed only after provider termination and the summary upload are confirmed; if the marker write is late or uncertain, the runner reads it back and reconciles it to pending within the cleanup reserve. If that reconciliation or any required confirmation is unavailable, the run remains incomplete. If the measured workload needs a longer approved envelope, revise the estimate and get approval before changing these bounds.

A run-specific config is rendered from the checked-in template only after the runner observes two distinct T4 UUIDs. Config validation checks the static topology and pinned model revisions. Each engine uses the existing `CUDA_VISIBLE_DEVICES` UUID binding in `VLLMEngine`. The runner records `nvidia-smi` compute process PID and GPU UUID evidence before traffic and verifies that owned compute PIDs disappear after gateway shutdown. The gateway lifecycle owns engine process groups and the runner independently verifies the gateway/protocol groups and remaining GPU compute processes.

The existing eight-case `benchmarks.multi_gpu_serving` protocol runs against loopback with interactive fault injection. During case 8, review the printed worker process-group and GPU PID/UUID mapping. The protocol then asks you to type `STOP`; only that exact confirmation sends SIGTERM to the selected configured worker group. For B and C, readiness can remain HTTP 200 while the model is degraded, so the protocol waits for the selected worker to become unavailable in `/metrics`. At the final handoff, type `STOP-GATEWAY` to signal the runner-owned gateway group. The runner then verifies the actual gateway exit code, all engine groups, descendants, and GPU process list. The protocol writes a running checkpoint after each case, so failures retain completed-case rows. The final artifact retains lifecycle checks.

## Interactive stdin check

Modal remote functions do not receive terminal input unless the function attaches to the interactive session. The probe calls `modal.interact()` and requests no GPU. Run it before any full placement command:

```bash
modal run -i modal_two_gpu_validation.py --probe-interactive-stdin
```

It should display a prompt and return `interactive_stdin_verified` after Enter. If it fails, stop here. Do not run the placement protocol. The probe itself is a short CPU-only remote invocation and may have a small charge. It has not been run as part of implementation.

## Per-command review checklist

Before each invocation, review the specific command and confirm all of these from the active Modal workspace:

- Workspace/profile and region are the intended ones, authentication succeeds, workspace budget and spend limits are understood, and there is no competing T4 run.
- The verified cache Volume already contains both exact revisions. The runner will fail closed if it does not; use the separately approved cache preparation workflow before a placement run.
- Current provider pricing, expected maximum run duration, image/volume/network charges, and an exact app/container stop command are known. A timeout is not a dollar cap.
- Review the requested resources and whether a full eight-case run fits the 900-second application budget. Confirm cleanup and container handoff before another placement.
- Approve the exact command for exactly one placement. The order is A, D, B, C; review D before authorizing B/C because they share its GPU 0 co-residency.

A command to present for review (do not execute as a batch):

```bash
modal run -i modal_two_gpu_validation.py --placement A
```

Then, only after reviewing and approving a separate command, substitute one of `D`, `B`, or `C`. Do not use `--detach`. Check the active app/container in Modal after every run and stop only the exact app created for that invocation if cleanup did not finish.

Estimate compute using current rates and provider billing rules:

```text
max seconds × (2 × current T4 rate + 4 × current physical-core rate + 8 × current GiB rate)
```

Add applicable image transfer/build, model-cache storage/download/egress, plan, taxes, and other workspace charges. No provider rate is embedded here because rates and billing terms change. See Modal's [GPU](https://modal.com/docs/guide/gpu), [timeout](https://modal.com/docs/guide/timeouts), [pricing](https://modal.com/pricing), and [budget](https://modal.com/docs/guide/budgets) references at approval time.

## Evidence and limits

Each run gets a unique directory on the `inference-two-gpu-validation-evidence` Modal Volume and a `summary-v1.json`. The summary includes status, timestamps, repository SHA when supplied, full copied-source bundle hash, selected config hash, environment/package metadata, model revisions, CUDA ordinal-to-UUID mapping, worker membership, per-case protocol rows, bounded sanitized gateway/protocol log tails, cleanup outcome, provider termination state, and remaining GPU process evidence. The protocol JSON is retained beside the summary. A caught exception writes `failed` or `incomplete` evidence before cleanup. A provider-level kill may interrupt the write; such a run has no complete evidence and remains incomplete. Evidence Volume storage may incur charges. Download and review raw artifacts before removing the Volume.

The summary records missing observations as unknown or absent; it does not infer results. Model identity, token throughput, latency, GPU utilization, and memory are descriptive for that run. The implementation does not claim an SLO improvement or completion of hardware validation. Mark the matrix supported only for layouts that pass the reviewed acceptance checks in the approved plan, with raw evidence linked.

| Layout | Placement | Hardware status |
|---|---|---|
| A | small-0 on GPU 0; large-1 on GPU 1 | Pending |
| D | small-0 and large-0 on GPU 0; GPU 1 observed idle | Pending |
| B | small-0 and large-0 on GPU 0; small-1 on GPU 1 | Pending |
| C | small-0 and large-0 on GPU 0; large-1 on GPU 1 | Pending |
