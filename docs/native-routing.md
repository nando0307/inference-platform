# Optional Rust routing selector

The multi-worker gateway defaults to `ROUTING_BACKEND=python`. Set
`ROUTING_BACKEND=rust` before starting `src.model_router:app` to use the optional
`inference-routing` wheel. Startup rejects unknown backend values and refuses
explicit Rust selection if the extension cannot import. The resolved selector is
injected once into the manager. Changing the environment of a running process
does not change routing. Startup logs the configured backend once.

Python retains exact-model eligibility, admission, queues, worker health,
lifecycle generation pins, dispatch authorization, streaming and cleanup. The
Rust function only selects over a copied eligible snapshot. It returns the
selected ID and new credits without retaining gateway state. Selection, pinning
and reservation have no intervening await. Python commits the cursor and credits
only after pinning and capacity reservation succeed. Both implementations use
the existing four policies and Unicode ID ordering; weights and signed credits
retain arbitrary precision. Invalid native arguments raise Python exceptions.

## Build and install

Python-only installations continue to use `requirements.txt`; no compiler or
native package is needed. For the Rust backend, build on the deployment OS and
architecture using its Python 3.12 interpreter:

```sh
python3.12 -m venv build-env
build-env/bin/pip install maturin==1.12.6
build-env/bin/maturin build --release --locked \
  --manifest-path rust-python-selector/Cargo.toml --out dist
.venv/bin/pip install dist/inference_routing-*.whl
ROUTING_BACKEND=rust MULTI_GPU_CONFIG=configs/serving-b.json \
  .venv/bin/uvicorn src.model_router:app
```

The separate binding crate depends on the independent Rust core; the core has
no PyO3 dependency. The mixed package includes the Python Candidate adapter and
the native tuple interface `inference_routing.select_tuples(candidates, policy,
cursor, credits)`. Candidate rows are `(id, inflight, queued, weight)`. Native
IDs must be unique, counts nonnegative, and weights positive. The binding's
Cargo lockfile and exact PyO3/Maturin versions pin builds.

CI retains the Python-only job and adds core/binding tests, rustfmt, clippy,
a release wheel built in a clean environment, wheel installation, and gateway
regressions using both selectors on Linux x86_64 and Python 3.12. Native replay
tests reuse the HTTP and manager behavior suites, including streamed responses,
exact-model routing, saturation, FIFO, cancellation, preparation failures and
health loss. Independent contract fixtures cover ties, Unicode, cursor wrapping,
eligibility changes, large integers and input immutability. Startup and lifecycle
tests verify import failure, pin failure and dispatch fencing.

## Measurements and rollout

Run the selector benchmark through an installed release wheel:

```sh
.venv/bin/python -m benchmarks.native_selector --wheel dist/inference_routing-*.whl \
  --output rust-python-selector/benchmarks/local
```

Committed [macOS measurements](../rust-python-selector/benchmarks/2026-12-01-macos-arm64/summary.json)
include [raw nanosecond samples](../rust-python-selector/benchmarks/2026-12-01-macos-arm64/raw.jsonl.gz)
and [environment and wheel digest](../rust-python-selector/benchmarks/2026-12-01-macos-arm64/environment.json).
Each measured call includes Candidate conversion and Python/native crossing.
Inputs include weights above 64 bits and signed credits, 2/16/128 candidates,
and all policies; five repeats follow 1,000 warmup calls per case.
These are shared development-host measurements, with other validation work
running concurrently, so tail latencies are noisy. They measure selector calls,
not gateway throughput or response latency. The small-snapshot native calls
were slower than Python, so these results provide no reason to change defaults.
Linux execution under Docker emulation establishes packaging and functional
compatibility; it is not production performance evidence.

Use staging first. A separately authorized canary must use an isolated worker
pool and explicitly enable Rust. Compare routing outcomes, errors, admission
latency, event-loop delay, throughput and response latency before expansion.
Roll back by restarting with `ROUTING_BACKEND=python`. This change does not
authorize a canary, deployment, paid GPU allocation, push, PR or merge.
