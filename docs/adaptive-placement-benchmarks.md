# Adaptive placement benchmark

This is an opt-in experiment harness for comparing one Python gateway and one
`least-inflight` routing policy in three worker layouts: static D, static B,
and a benchmark-only adaptive D/B controller. It does not install a production
controller, change the simulator planner, or use a planner recommendation to
change live placement. Python remains the owner of workers, tokenizer/runtime,
GPU locks, health, and placement lifecycle. The runner uses the existing
`LivePlacementAdapter` and `PlacementExecutor.execute_live` path.

## Controller

The controller observes current manager-owned queue and in-flight counts once
per second. It never reads the trace's phase labels or future arrivals. It uses
10-second windows and requires 10 scheduled observations with no gap over two
seconds. A stale/missing sample, a health or lifecycle ownership mismatch, or
unexpected membership invalidates the window and resets hysteresis.

- D to B: small-0 has a nonempty queue in at least five samples in each of
  three consecutive valid windows.
- B to D: every small-worker queue is empty and total active small requests is
  at most one in each of six consecutive valid windows.
- Successful placement commits start a 90-second minimum residence period.
- One transition may be pending. Each arm allows at most four attempts.
- The controller stops making decisions at active second 720. It starts an
  operation only if its 390-second add or 210-second remove budget plus the
  30-second compensation allowance fits before that boundary.
- A rejected, rolled-back, or degraded operation disables further decisions
  for that arm. The run continues only when the adapter proves the prior
  placement safe; an unproven layout stops the arm and enters cleanup.

No transition is forced. A complete adaptive arm may finish with no transition;
its report records `adaptive_exercised: false`.

## CPU acceptance

The policy unit tests exercise fixed thresholds, boundaries, missing/stale
observations, minimum residence, attempt bounds, and operation failure behavior.
`tests.test_adaptive_placement_runner` starts the real Python gateway and
controlled HTTP workers over TCP, drives D-to-B pressure and B-to-D quiet-window
plus minimum-residence transitions, validates responses, and verifies worker
and lifecycle cleanup. Comparator tests run its real CLI against mismatched
identities and incomplete active telemetry, preserving diagnostic reports.
These CPU fixtures do not establish vLLM/T4 performance or policy quality.

Run the tests and lint from the repository virtual environment:

```sh
.venv/bin/python -m unittest tests.test_placement_policy tests.test_placement_compare tests.test_adaptive_placement_runner -v
ruff check benchmarks/adaptive_placement.py benchmarks/adaptive_placement_runner.py benchmarks/placement_policy.py benchmarks/workload_generator/placement_compare.py benchmarks/workload_generator/executor.py tests/test_placement_policy.py tests/test_placement_compare.py tests/test_adaptive_placement_runner.py src/model_router.py
```

The real-TCP acceptance requires loopback binds. Linux CI runs it as a required
part of the full `unittest discover` job.

## T4 operator procedure

The Modal launcher is separate from normal gateway startup. First verify the
branch is clean, the Modal profile is correct, the two pinned model snapshots
are present in the shared offline cache, and the current workspace budget and
regional rate. Run preflight before approving any allocation:

```sh
modal profile current
modal run modal_adaptive_placement.py --preflight
```

After preflight confirms the source commit, workload, GPU class, container
count, cache, and duration, start the comparison only with a reviewed exact
cost estimate and the explicit `RUN-ADAPTIVE-DB` confirmation. The run uses one
host with two T4s, one container, 4 CPUs, 8 GiB RAM, zero retries, and a 21,000
second remote budget under a 21,600 second provider timeout. No GPU is allocated
by preflight. The allocation is never started automatically by tests or CI.

The launcher generates one `adaptive_db_15min` trace with seed 42 and cached
pinned tokenizers, then reuses the exact trace and D/B config bytes for all nine
arms. Each arm runs one gateway at a time with three validated unmeasured
warmups per model, then a full 900-second replay (720 seconds of offered
traffic and 180 seconds of drain). Requests unfinished at second 900 are
canceled and the arm is diagnostic, with no additional completion window. Fixed sequence:

| Block | Arm order |
|---|---|
| 1 | static-D, static-B, adaptive |
| 2 | static-B, adaptive, static-D |
| 3 | adaptive, static-D, static-B |

This position balancing does not remove every order effect. Each next arm
starts only after prior workers, lifecycle ownership, and GPU compute activity
are proven clear. Any unproven cleanup aborts later arms. Artifacts are stored
outside the repository on the owner-only Modal evidence Volume. Retrieve the
run directory printed at completion, including the trace, arm results and
metadata, observations/events, and comparison report. Never publish request
prompts, generated output, bearer tokens, token arrays, or process command lines.

To compare an already collected trace and nine result files locally, use the
separate command below. It preserves diagnostic reports for incomplete or
client-limited runs and returns nonzero when the matched comparison is
ineligible. The supplied trace and metadata must match every arm's exact-byte
SHA-256 digests:

```sh
.venv/bin/python -m benchmarks.workload_generator.placement_compare \
  --trace /secure/run/trace.jsonl \
  --static-d /secure/run/static-d-1/results.jsonl /secure/run/static-d-2/results.jsonl /secure/run/static-d-3/results.jsonl \
  --static-b /secure/run/static-b-1/results.jsonl /secure/run/static-b-2/results.jsonl /secure/run/static-b-3/results.jsonl \
  --adaptive /secure/run/adaptive-1/results.jsonl /secure/run/adaptive-2/results.jsonl /secure/run/adaptive-3/results.jsonl \
  --output /secure/run/placement-comparison.json
```

The report separates JSON and SSE and reports combined request counts by block,
phase, and model. It includes outcome counts, completion and scheduled latency,
first streamed text, client scheduling delay, queue wait, within-10-second-SLO
completion counts and goodput per active-window second, active-window output
token rate, drain completions, transition timing, and GPU coverage/distributions
for active traffic [0, 720) seconds, with drain [720, 900) telemetry reported
separately. Each arm needs both identified GPUs measured for at least 684 of
720 active seconds (95%) to be comparison-eligible; absent or lower coverage
remains diagnostic, regardless of drain coverage. Contradictory availability
is diagnostic, and unavailable devices contribute no distribution values.
Result identities and measured fields must match the supplied trace for
comparison eligibility; completed tokens cannot exceed each trace request's
`max_tokens`, and queue wait cannot exceed request lifetime. Latency and offset
consistency permits two milliseconds for adjacent clock reads and serialization
precision. Failed warmup status and server request
identity are persisted privately as each warmup finishes. Routable replica time uses recorded readiness, drain and
commit events; incomplete event coverage makes the comparison ineligible.
Transition disruption counts requests whose execution overlaps an operation and
reports uncertain overlap separately when completion time is missing. Percentiles
include sample counts. Missing telemetry and timings remain unavailable.
Differences are descriptive per matched block;
the report neither declares a winner nor treats requests as independent
replicates.

## Rollback and evidence

This experiment does not change the default Python gateway or enable background
placement decisions. Stop using the harness by not invoking its explicit
launcher. A failed or interrupted arm is diagnostic and must not be resumed or
replayed; retain its ownership/journal state for operator recovery. The
comparison itself is not a performance claim until all nine compatible arms,
cleanup proofs, and final evidence checks succeed. GPU validation and measured
performance status remain unmeasured until the separately approved T4 run is
completed and its artifact review is published.
