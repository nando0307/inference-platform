# Autonomous Engineering and Feature Delivery Mandate

Updated 2026-12-04. This repository-owned mandate records Captain's standing instructions. Earlier external contracts were not recovered from repository files or Git history; protocol design uses the approved contract-first fallback.

## Delivery authority

Proceed independently with routine engineering, repair, verification, independent review, durable feature branches, and separate merge-ready PRs. Never automatically merge, allocate paid GPUs, bypass verification, or change global Firstmate configuration. Use Sol-6.1 for routine decisions and coordination. Before escalating a stuck worker, obtain independent higher-capability root-cause analysis. Preserve source and repair commits. Verify the exact final head and current CI after changes; previous-head evidence does not establish readiness. Present high-risk decisions to Captain.

## Reconciled state

| Workstream | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Gateway lifecycle ownership | Merged #17 | Generation pins, dispatch fencing, retirement and recovery invariants remain mandatory |
| Placement executor | Merged #19 | Simulated execution; no hardware claim |
| Static two-T4 serving | Merged #20 | A-D operator evidence on recorded commits; fresh D protocol run on 2026-12-04 |
| Live placement adapter | Merged #21 | D/B round-trip and injected activation compensation completed on historical commit 7852be0; recovered summaries linked in evidence index. Later-head acceptance and adaptive benchmarking remain separate |
| Capacity calibration | CLI merged #22; Modal runner maintenance pending | Low-rate D run completed; see performance evidence index |
| Rust HTTP gateway | Implemented on `feat/rust-gateway-http`; Python remains the default | Local subprocess acceptance covers both models, pre-forward rejection, uncertain retention, proven retirement, and preparation disconnect; Linux CI required. See the gateway status and evidence index below |
| Continuous batching | Implemented through vLLM | T4 experimental evidence; no custom scheduler claim |
| KV-cache behavior | Research implemented | Production-style manager remains open |
| Adaptive placement | Planner/simulator implemented | Matched adaptive hardware benchmarks remain open |

## Ordered shipments

Calibration maintenance is separate from gateway work. Then deliver feat/gateway-control-protocol, feat/gateway-control-integration, feat/rust-gateway-http, feat/rust-gateway-streaming, feat/rust-gateway-benchmarks. Check actual prerequisite merges before dependent implementation; do not merge prerequisites yourself. Contract drafting may proceed independently of calibration maintenance. If original contracts cannot be recovered, publish the reviewed protocol specification first and wait for Captain's merge before integration.

Python retains process and GPU lifecycle authority. Preserve owner epochs/fences, generation pins, dispatch authorization, uncertain-request retention until verified completion or generation retirement, bounded admission, process ownership and cleanup proof. Admission closure during placement drain must allow accepted work to finish. No automatic replay of uncertain dispatch.

## Subsequent experiments

1. Use recovered live transition and compensation summaries; review code differences and plan only missing hardware acceptance.
2. Establish capacity boundaries; compare static and adaptive policies on matched traces, reporting SLO goodput, disruption and resources.
3. Profile a reproducible, demonstrated GPU bottleneck.
4. Select a concrete KV-cache memory/admission problem from evidence before management changes.
5. Move orchestration to Rust only for demonstrated benefit with equivalent safety.
6. Define distributed workload/topology requirements before selecting an execution architecture.

Each paid experiment requires Captain's explicit allocation authorization. Separate static serving from adaptive validation, low-rate from saturation measurements, vLLM batching from custom scheduling, cache research from cache management, and CPU microbenchmarks from end-to-end inference performance. Do not claim unmeasured improvement. Track implementation, automated verification, hardware evidence and publication separately rather than a global completion percentage.

## Rust HTTP gateway evidence fields

| Field | Status |
|---|---|
| Implementation status | Implemented; explicit opt-in; Python remains default |
| Automated acceptance status | Local Rust tests and real Python/Rust/worker subprocess acceptance passed; required Linux CI pending |
| Verified commit | Populate from the final pushed PR head after no-mistakes and CI |
| PR | Pending publication |
| GPU validation status | Not run; no GPU allocation was requested |
| Performance measurement status | Not measured; no performance claim |
