# Live placement adapter: experimental D/B transitions

The opt-in `LivePlacementAdapter` runs inside the existing local `MultiWorkerManager`. It supports one-replica transitions between D and B when every worker retained across the transition has the same complete `Worker` definition. It never replaces the request gateway or acquires a second lifecycle owner.

The D/B source layouts share `small-0` and `large-0`; B adds `small-1` on GPU 1. D-to-B starts the worker, verifies model readiness and an initialized CUDA context record, then publishes it to request selection through a manager-owned placement commit. The record must match the expected GPU UUID, worker ID, pinned revision, per-start nonce, process group, process start time, and owned process ancestry. B-to-D first changes the worker to draining so new requests cannot select it, waits for admitted and queued work to settle, then stops and retires its generation. The gateway remains open for requests to retained replicas.

## Wiring

The caller supplies validated placement configs, creates a single worker catalog, and starts only the initial layout:

```python
from src.live_placement_adapter import LivePlacementAdapter, catalog_config
from src.model_router import create_app

configs = {"B": config_b, "D": config_d}
catalog, initial_workers = catalog_config(configs, "D")
app = create_app(
    config=catalog,
    placement_configs=configs,
    initial_workers=initial_workers,
)

async with app.router.lifespan_context(app):
    adapter: LivePlacementAdapter = app.state.placement_adapter
    result = await adapter.transition(
        "B",
        operation_id="operator-generated-unique-id",
        deadline=asyncio.get_running_loop().time() + 900,
    )
```

Call the reverse transition with a new operation ID to return to D. Deadlines use the running asyncio loop's monotonic clock. Operation receipts are currently held in process memory; a retry with the same ID and target returns the prior result only after fresh membership, readiness, engine liveness, execution-spec, and added-worker identity checks. Reusing an ID for another target is rejected.

`catalog_config` rejects worker IDs whose definitions differ across supplied layouts. That currently excludes A/C transitions where `small-0` memory budgets differ and A's `large-1` endpoint differs from C. It also rejects configs with different model pins or GPU topology.

## Preflight and failure behavior

The target's declared per-GPU engine budgets must leave the configured memory reserve. Before starting a new replica, the adapter samples NVML for that physical UUID and requires observed free memory at least as large as the new worker's declared budget. Missing telemetry or insufficient free memory rejects before startup. This is a conservative admission estimate, not a measured startup peak or proof that CUDA allocation will fit. Stopping a replica requires another ready replica for the same model.

The manager fences startup and drain with worker generation checks, keeps the gateway as lifecycle owner, starts workers under a per-GPU initialization lock, and uses its existing process-group journal. Startup identity failures trigger a separately bounded compensation attempt. If cleanup cannot be confirmed, the worker remains `cleanup_failed` and the transition does not commit a new placement label. Review manager and lifecycle snapshots after an incomplete result; do not infer success from an HTTP port or a stale operation result.

## Current verification and limits

CPU integration tests cover D-to-B-to-D membership changes through a live `MultiWorkerManager` with a controlled engine, gateway request selection across the new replica, unknown-memory rejection, configuration mismatch rejection, runtime identity rejection with compensation, and the existing GPU evidence verifier. The controlled-engine verifier is test-only evidence. It does not exercise CUDA, vLLM extension loading, Modal, or physical GPU identity.

Actual `VLLMEngine` replica starts require the initialized CUDA context record and owned process ancestry before the new worker can become routable. The approved T4 acceptance exercised this path on the exact source bundle recorded in the [hardware evidence](performance-evidence.md#live-placement-t4-acceptance---merged-implementation---2026-12-12); it does not establish compatibility on other source bundles or hardware. The current memory preflight uses a conservative declared budget as the incremental estimate; startup peak calibration remains required. Do not interpret this bounded experiment as proof of a production-safe transition.

The supported adapter action is an explicit in-process transition request; the normal gateway app can attach it without adding a public control endpoint. A bounded experiment runner and local placement-operation interruption journal are provided below. Interrupted operations require operator inspection and manager recovery rather than automatic replay. This adapter does not itself provide a periodic controller, remote worker support, or A/C transitions. A separate benchmark-only adaptive D/B controller and matched-comparison harness are documented in [adaptive placement benchmarks](adaptive-placement-benchmarks.md); they do not enable unattended production placement changes. Approved T4 D-to-B-to-D and injected compensation acceptance completed on merged source `a86de6f`; see the [verified hardware evidence](performance-evidence.md#live-placement-t4-acceptance---merged-implementation---2026-12-12). That result applies only to its recorded source bundle and scenarios.

## Bounded experiment commands

Inspect either scenario packet on CPU first. The gateway preflight does not
allocate a GPU:

```bash
python -m src.live_placement_experiment \
  --config-b configs/serving-b.json --config-d configs/serving-d.json \
  --scenario round-trip --preflight
```

The required Modal CLI preflight commands are:

```bash
modal run modal_live_placement.py --scenario round-trip --preflight
modal run modal_live_placement.py --scenario compensation --preflight
```

The CPU CLI test exercises both commands through Modal's argument parser and
local-entrypoint dispatch with the App run context isolated from the provider;
it forbids network access and remote function calls. Operators must still run
both commands with an authenticated profile and review their actual output
before approving any GPU allocation.

After reviewing current Modal rates, workspace budget, and the exact commit,
create a clean detached worktree at the verified implementation PR merge commit.
Use that same commit for both runs. Confirm the intended Modal profile, offline
cache, workspace budget, and that no other live-placement run is active. Then
launch the round-trip interactively:

```bash
git worktree add --detach /private/tmp/live-placement-t4-approved <verified-merge-sha>
cd /private/tmp/live-placement-t4-approved
git rev-parse HEAD
modal profile current
modal run -i modal_live_placement.py --scenario round-trip \
  --approved-cost '<reviewed allocation estimate and workspace budget>'
```

The local entrypoint prints the commit, two-T4 allocation, 1568-second envelope,
evidence volume, and emergency stop instruction before requiring `RUN-LIVE`.
A separate, fresh allocation tests compensation. Review the round-trip result,
confirm cleanup and provider termination, then review current rates and approve
the compensation cost independently:

```bash
modal run -i modal_live_placement.py --scenario compensation \
  --approved-cost '<separately reviewed allocation estimate and workspace budget>'
```

Type `RUN-LIVE` only after approving each exact allocation. Inspect the local
finalized summary and private request, event, cleanup, and provider-stop records
before proceeding to the next scenario. If a run is incomplete or cleanup is
uncertain, keep its original artifacts, inspect the provider, and do not retry
or start the next run until the cause is understood.
The preflight minimum includes initial D startup, replica startup, traffic,
graceful drain, stop, recovery, and cleanup. These are ceilings, not measured
runtime predictions. The wrapper never retries an allocation automatically.

Ordinary continuity traffic has at most one request per model at a time and
waits one second after each pair completes. The round-trip scenario makes one
bounded exception after B commits: it submits a second small-model request
while the first accepted request still owns capacity. Under the configured
`least-inflight` policy, this lets the second request select `small-1`. The
runner starts B-to-D from that request's admission event, then requires the
request to finish and release its pin after drain begins. For this drain, the
runner tags its designated large-model attribution probe and requires its
validated 64-token completion to remain pinned through drain; a gateway
completion barrier holds the selected `small-1` request until that large request
settles. CPU tests exercise these gateway barriers over real TCP. The live run
records barrier, admission, drain, and release events by request ID. If either
probe is not attributed and completed as required, round-trip acceptance remains
incomplete.

The runner also records bounded request windows around each placement operation.
For D-to-B and compensation, each model must complete a validated request while
the operation is in progress; compensation requires those completions before the
typed post-readiness, pre-commit activation failure is injected. For B-to-D,
the acceptance requires a large-model completion while the small replica is
draining, in addition to the accepted small-model request finishing and releasing
its pin after drain starts. The `operation_windows` records include operation
timestamps, request IDs, and completed models so reviewers can inspect the
request-level evidence. A transition that reaches the expected final placement
without these request windows is incomplete.

Control calls execute inside the normal gateway process. Normal authenticated
HTTP requests continue during changes. The child log is private under
`<run-id>/child.log`; provider and CLI stdout show only a receipt, not raw
request, event, or snapshot rows. Raw operation and process records stay
private; the finalized local summary is written under
`two-gpu-validation-results/<run-id>/summary-v1.json`. Remote records remain
pending until provider shutdown is confirmed locally. A remote checkpoint
records `evidence_commit: commit_pending` before the volume commit; only the
local finalized summary records `committed` after that commit returns. The
remote checkpoint is not a receipt for its own persistence. Downloaded evidence
is excluded from subsequent image packaging and source hashes.

Placement intent and terminal evidence are atomically written beside the local
worker lifecycle journals. A new adapter that finds this file blocks further
operations. After the prior manager is gone, its groups are proven absent, and
an explicitly chosen layout has freshly started, an operator may invoke
`await acknowledge_reconstructed_layout()` in process to archive the interrupted
record. This never replays an expired forward action. Uncertain ownership must
be resolved by operator/provider cleanup rather than signals to an old PGID.

The live executor entrypoint is `PlacementExecutor.execute_live(target, adapter,
operation_id=..., deadline=...)`; simulation recommendations remain on the
existing `execute()` path. Live returned outcomes include explicit mode and
operation ID. Cancellation propagates while durable interruption evidence and
manager-owned lifecycle tasks retain the recovery obligation.

## Recovered operator hardware evidence

The [performance evidence index](performance-evidence.md#recovered-db-live-transition-evidence---2026-12-04) records recovered historical D/B runs on commit `7852be0`. Newer approved round-trip and compensation acceptance on `a86de6f` is recorded [here](performance-evidence.md#live-placement-t4-acceptance---merged-implementation---2026-12-12). Broader interruption scenarios, later source changes, unattended adaptation, and measured adaptive performance remain separate acceptance work.
