# Adaptive placement: simulation and dry-run only

`src/placement_planner.py` produces versioned recommendations. `benchmarks/placement_simulation.py` is a separate CPU-only discrete-event experiment. Neither module calls a serving endpoint, allocates a GPU, starts/stops/replaces a worker, changes routing, or executes a recommended placement. Never interpret these outputs as a migration plan safe to execute on hardware.

## Repository inputs and provenance

`configs/serving-{a,b,c,d}.json` are loaded through `src.serving_config.load_config` (including pinned revisions, physical GPU UUIDs and CUDA ordinals). Their actual worker mappings are: A = `small-0` on GPU 0, `large-1` on GPU 1; B = `small-0` + `large-0` on GPU 0, `small-1` on GPU 1; C = `small-0` + `large-0` on GPU 0, `large-1` on GPU 1; D = `small-0` + `large-0` on GPU 0. These are configuration declarations, **not measured capacity**. The same two physical UUIDs form the fixed budget for every policy. Configured `memory_utilization: 0.5` is a per-process budget, not a measured model footprint. No GPU memory telemetry, worker health, or observed SLO capacity is inferred from that field. The optional serving `/metrics` exposes worker readiness and GPU memory, but this experiment does not consume live metrics.

The simulator separately assumes a per-model demand bound of **100 requests/s**, dedicated replica service rates of **0.7 small / 0.45 large requests/s**, a **0.7 multiplier per worker when sharing one GPU**, footprints **0.35 small / 0.40 large of GPU memory**, a **10-second completion SLO**, and **two simultaneous + two queued requests per worker**. All are illustrative; co-residency, throughput, latencies, and footprints have **not** been hardware-validated. Per-worker service seconds/request is `1 / (dedicated_rps × shared_multiplier_if_colocated)`. Every policy uses identical rates, footprints, scenario traces, SLO, concurrency, and service rule. Prompt/output lengths and cancellations come from the existing seeded workload trace; token lengths are retained in trace metadata but this simplified service rule does not predict token-specific latency. No single-T4 smoke result establishes capacity here.

## Schemas and pure planner

`Snapshot`, `Profile`, `History`, `Step` and `Recommendation` are frozen Python dataclasses. Snapshot and recommendation have `schema_version: 1`; `Recommendation.to_dict()` is JSON serializable. Snapshot identifies observation boundary `at_s`, separate sample timestamps and provenance (`assumed`, `simulated`, or `measured`) for incoming per-model RPS (with an explicit per-model upper bound), per-replica SLO-compliant RPS, and per-replica GPU memory fractions; `worker_ready` distinguishes true, false, unknown. `shared_gpu_factor` is explicitly supplied. Revision and GPU UUID consistency are checked against loaded configurations. Unknown or missing required fields and samples older than `max_age_s` **hold**, never silently become zero. An explicit observed zero is valid. Demand above its bound, future timestamps, time reversal, invalid numeric values and unsupported provenance/schema are rejected. Passing a `measured` label is a caller assertion, not measurement by the planner.

For each candidate, steady-state feasibility requires at least one configured and ready replica of every required pinned model; for each physical GPU, sum of replica memory fractions must not exceed `1 - memory_reserve`. Separately, the transition search starts with current workers, adds workers before removing workers when safe, checks the full intermediate resource budget and required-model availability after every step, and rejects paths with no safe next move. An addition is not available until its step completes; a removal remains available until its step completes. Existing simulated requests drain before removal. The actual service never follows this plan. Unknown readiness of even an inactive candidate worker holds all recommendations rather than speculating it can start. `src/placement_executor.py` is a separate opt-in, in-memory simulated executor only. `await PlacementExecutor(configs).execute(recommendation, runtime)` accepts an independent **async simulated runtime adapter** (see `SimulatedRuntime`) exposing `snapshot()` and `command(action, worker, expected, *, reserve, models, deadline)`. The adapter owns membership, eligibility, worker evidence and placement commits. Its commands must fence expected generation/state and recheck fresh memory, readiness and model availability atomically at mutation commit; synchronous callbacks or live worker managers are unsupported. The executor journals intent, reconciles retries against fresh adapter snapshots, and serializes all placements on their stable shared GPU resources. `SimulatedRuntime.command("start", ...)` advances the worker generation and leaves it starting and unroutable; independent simulated worker evidence must mark it running and ready before a separate routed commit. Unroute and completed drain precede stop. Startup, drain, shutdown, activation and evidence reads are separately bounded. The injected monotonic clock must use the event loop's time base so `asyncio.timeout_at` can cancel blocked operations, including in virtual-clock tests. `Result.workers` and `Result.placement` are `None` when actual state cannot be verified; `last_verified` identifies only the last successfully observed snapshot, **not** the current actual state. Results and events are simulated outcomes, not safe instructions or evidence for live hardware placement. TTL uses executor monotonic time, not planner `at_s`; the journal is process-local and not crash-durable. It never invokes a serving lifecycle, router mutation, or GPU.

At horizon `H` seconds, placement score (requests) is `H × Σ_model min(estimated_demand_rps, placement_capacity_rps)`. Each transition step of assumed `impact_s` seconds incurs `impact_s × Σ_model max(0, min(demand, candidate_capacity) - min(demand, step_capacity))` **estimated lost candidate requests**. The candidate net score subtracts these losses, and must strictly exceed the current score by at least 15% (strictly exceed the threshold, not equal it). The total assumed transition duration must fit inside the horizon. Losses cannot be offset by transient capacity gains. The step estimate uses *pre-step* serving capacity for the entire impact interval, matching the simulator's membership change at step completion (and drain wait before removal); estimated loss is still not an observed loss. This is a dimensional conversion from seconds × requests/second to requests, not a hardware measurement. The current placement wins ties; among equally scoring eligible candidates, placement name is ascending. All candidates have explicit rejection reasons and scores when steady-state feasible. A recommendation includes its transition steps, costs, assumptions, provenance, timestamps, current/candidate placement and updated immutable history.

## Observation and time semantics

Time is monotonic simulated seconds from scenario start. Observation window `i` is `[(i-1) × interval_s, i × interval_s)`; arrivals at its right boundary belong to the *next* window. At boundary `i × interval_s`, queued completions and transition steps are resolved first, then the previous interval's arrival counts produce one demand sample, then arrivals at the boundary are processed. No service outcomes, phase definitions, future scheduled requests, or later telemetry enter a recommendation. A missing/stale window clears the demand filter and candidate streak; next valid sample initializes EWMA to its observed RPS, not zero. On contiguous valid windows, `alpha = 1 - exp(-interval_s / ewma_s)` and `next = previous + alpha × (observed - previous)`. A missing interval also resets the streak. Three consecutive eligible windows must agree on the same candidate; otherwise the candidate/streak restarts. For standalone dry-run recommendations, `last_change_s` is the recommendation timestamp until the caller supplies an observed placement activation time; in the simulator it is replaced with the completion time of the final transition step. Cooldown and minimum residence start at that activation time; another switch is forbidden while `t - last_change_s < max(cooldown_s, residence_s)`; equality allows it. The initial placement has no historical switch timestamp and is eligible after the observation gate. A simulated transition remains pending until all its steps finish, and further planner calls pause during it. Delayed drains may make actual simulated impact exceed the fixed planning estimate.

Profiles are **illustrative simulation settings, not production settings**:

| Setting | conservative | short-experiment |
|---|---:|---:|
| EWMA timescale | 300 s | 30 s |
| Evaluation interval | 60 s | 10 s |
| Consecutive windows | 3 | 3 |
| Improvement threshold | 15% | 15% |
| Cooldown | 600 s | 60 s |
| Minimum residence | 900 s | 90 s |
| Memory reserve | 20% | 20% |
| Planning horizon | 300 s | 300 s |
| Assumed transition step | 10 s | 10 s |
| Maximum telemetry age | 120 s | 20 s |

Each `Profile` field is configurable with `dataclasses.replace`; all defaults are explicit in machine-readable outputs. Horizon, step impact, freshness bounds and evaluation interval are simulation choices, not production recommendations.

## Run and inspect

```bash
python -m unittest tests.test_placement_planner -v
python -m benchmarks.placement_simulation --scenario all --profile short-experiment \
  --sensitivity --output /tmp/placement-simulation.json
python -m benchmarks.placement_simulation --scenario mixed_15min --profile conservative \
  --output /tmp/placement-conservative.json
```

All outputs are schema-versioned JSON and explicitly labeled `simulation-suite`, `simulation-comparison`, `simulation`, or `simulation-sensitivity`. The suite compares static A/B/C/D and adaptive starting from A on the *same generated trace*, with no live deployment or warmup (`warmup_s: 0`, measurement over the scenario duration). It reports offered requests, simulated SLO goodput (completed within 10 s, not canceled), unmet demand, rejected, late/canceled, switch count, and separately **estimated** transition-lost requests. Work already admitted can complete after the measurement end; offered arrivals are limited to the declared duration. Scenarios are `balanced`, `small_peak`, `large_peak`, `alternating_peaks`, `sudden_spike`, `microburst`, `overload`, `idle`, and `mixed_15min`; missing/stale telemetry can be exercised end-to-end in the static-versus-adaptive comparison with `--telemetry-gap missing` or `--telemetry-gap stale`; both run the identical trace, while unavailable adaptive inputs produce explicit hold recommendations and preserve placement. The Python `run(..., missing_windows=(...), stale_windows=(...))` interface supports targeted injection. The sensitivity run varies EWMA (30/60/300 s), cooldown (60/120 s), and residence (90/180 s) across small peak, large peak, alternating peaks and mixed 15-minute scenarios. Its comparisons are exploratory, not parameter optimization or causal hardware evidence.

The executor's startup (30 s), drain (10 s), and shutdown (10 s) bounds are explicit simulated policy defaults, not hardware guarantees. Unknown resource evidence is rejected; safe completion does not imply live placement is supported.

Limits: no real service-time distribution, token-length dependence, GPU scheduler contention measurement, observed demand integration, noisy telemetry calibration, request retry behavior, queuing calibration, live executor, scaling, RL, tensor parallelism, GPU kernels, or performance/SLO claim. Planner recommendations are dry-run outputs; executor results are simulated only and are not safe instructions or evidence for live hardware placement.

## Simulated executor contract and outcomes

The adapter owns all runtime state. A snapshot must contain every configured worker's generation, lifecycle state, readiness, routing eligibility, inflight count and sample time, plus independently timestamped memory evidence. Refreshing one memory sample does not refresh any other sample. Commands compare the expected snapshot and atomically recheck resources, required-model availability and lifecycle preconditions at commit. A same-membership restart increments the generation. Starting never implies readiness; the simulation driver must supply independent readiness evidence. Stopping requires an unrouted worker with no inflight work, including during compensation.

The async adapter must cooperate with cancellation: snapshot and command awaits must propagate cancellation and must never schedule detached mutations after returning or timing out. Cancellation propagates to the caller while the process-local journal retains intent and phase deadlines. Retrying the same recommendation reconciles committed effects and resumes unexpired forward work or compensation; an expired forward phase instead compensates after a separately bounded recovery observation. An expired compensation phase can start a new bounded compensation attempt only after fresh recovery evidence, while the prior attempt's deadline remains journaled. Recovery observations share one monotonic budget across reconciliation and terminal verification. Conflicting recommendations on those GPU resources are rejected while work remains unfinished. Serialization is scoped to one executor instance, which must be reused for a runtime resource group. There is no durable recovery across process loss and no coordination between separate executor instances.

| Status | Meaning |
|---|---|
| `rejected` | Unsupported input or unsafe preflight; this invocation made no executor mutation. A rejected retry can observe mutations from an earlier invocation. |
| `failed` | Execution failed and the original placement was freshly confirmed without a confirmed executor mutation. |
| `rolled_back` | Mutations occurred and the complete original placement was freshly confirmed restored. |
| `succeeded` | Target membership, readiness, routing eligibility and placement activation were freshly confirmed. |
| `degraded` | Restoration or authoritative verification remains incomplete. Returned placement and membership describe observed state when available. |

If observation fails, current placement and membership are unknown (`None`); `last_verified` remains historical evidence. Successful cached retries perform fresh verification without repeating mutations. Cached `failed` and `rolled_back` outcomes also require the entire original placement ready and eligible. Structured events include lifecycle attempts, reconciliation, rejection, phase timeout, rollback and terminal outcomes; they are bounded process-local diagnostics rather than a durable audit log.

CPU acceptance covers real planner recommendations with planner-relative sample times kept separate from runtime monotonic deadlines, all twelve directed A-D transitions with synthetic memory evidence, and interruption before and after forward and compensation commits, including activation. Run `python -m unittest tests.test_placement_executor tests.test_placement_execution -v`. These scenarios make no measured capacity or hardware safety claim. Static two-T4 validation is recorded separately. An experimental live D/B adapter now has CPU coverage, but its hardware transition acceptance and measured adaptive benchmarks remain outstanding; see [the live adapter guide](live-placement-adapter.md).

## vLLM capacity calibration

`benchmarks/capacity_calibration.py` measures one configured model at a time against an already-running OpenAI-compatible serving endpoint. It records the serving config SHA-256 and model revision, runs sequential warmups, then sends constant-rate open-loop steps with a bounded in-flight count and pending queue. Every offered sample is retained with its scheduled and submitted time, outcome, HTTP status, latency, queue wait, and token counts. Each step records pre/post `/health`, `/ready`, `/v1/models`, and `/metrics` snapshots; preflight requires only healthy and ready status, while warmup verifies the returned model identity. The summary separates offered, submitted, generator-dropped, completed, rejected, failed, timed-out, and within-SLO goodput counts. It does not control placement or start/stop workers.

Example against an explicitly selected running D placement:

```sh
python -m benchmarks.capacity_calibration \
  --url http://127.0.0.1:8000 \
  --config configs/serving-d.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --rate 0.1 --rate 0.2 --rate 0.4 \
  --duration 30 --max-inflight 4 --max-pending 8 \
  --output artifacts/capacity-d-small-01.json
```

Repeat with the same prompt, token limit, rates, and SLO for each model and placement being compared. Choose an output path that does not already exist. Run rates low-to-high and stop the sweep after the observed failure, rejection, or SLO boundary; the runner bounds each rate step to 600 seconds, request timeouts to 120 seconds, total runtime (including warmups and draining) to one hour, and scheduled work to 100,000 requests per invocation. A single-model run characterizes that model under the declared placement, not mixed production traffic. These measurements are tied to the exact host, serving config, revisions, prompt, generation settings, queue bounds, and SLO. They are not universal capacity claims, and they do not alone establish that a placement transition is safe. Do not start paid GPU resources for this command without separately approving the specific allocation.

If the serving API is configured with `INFERENCE_API_TOKEN`, export that variable in the shell before running the command. The token is sent as a bearer credential and is never written to the evidence file.
