# Autonomous Engineering and Feature Delivery Mandate

Updated 2026-12-08. This repository-owned mandate records Captain's standing instructions. Earlier external contracts were not recovered from repository files or Git history; protocol design uses the approved contract-first fallback.

## Delivery authority

Proceed independently with routine engineering, repair, verification, independent review, durable feature branches, and separate merge-ready PRs. Never automatically merge, allocate paid GPUs, bypass verification, or change global Firstmate configuration. Use Sol-6.1 for routine decisions and coordination. Before escalating a stuck worker, obtain independent higher-capability root-cause analysis. Preserve source and repair commits. Verify the exact final head and current CI after changes; previous-head evidence does not establish readiness. Present high-risk decisions to Captain.

## Reconciled state

| Workstream | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Gateway lifecycle ownership | Merged #17 | Generation pins, dispatch fencing, retirement and recovery invariants remain mandatory |
| Placement executor | Merged #19 | Simulated execution; no hardware claim |
| Static two-T4 serving | Merged #20 | A-D operator evidence on recorded commits; fresh D protocol run on 2026-12-04 |
| Live placement adapter | Merged #21; acceptance runner merged #32; drain-continuity repair merged #34 | D/B round-trip and injected activation compensation completed on merged source `a86de6f`; the evidence index records automated acceptance, exact source commit, PRs, GPU validation, and the absence of performance measurements. Adaptive placement benchmarking remains open |
| Capacity calibration | CLI merged #22; D runner merged #23; correctness maintenance merged #30 | Historical low-rate D evidence remains unchanged; no new GPU run or performance measurement was part of PR #30 |
| Rust HTTP gateway | Merged #27-#28; Python remains the default | See the [gateway status and evidence](performance-evidence.md#rust-http-gateway-and-streaming-implementation-status---2026-12-05) |
| Rust gateway streaming | Merged #27-#28; Python remains the default | HTTP/1.1 chunked subprocess tests cover incremental delivery, terminal acknowledgement ordering, truncation, malformed output, idle streams, and client disconnect; see the [gateway evidence](performance-evidence.md#rust-http-gateway-and-streaming-implementation-status---2026-12-05) |
| Rust gateway benchmarks | Implemented on `feat/rust-gateway-benchmarks`; Python remains the default | PR #29 merged. A complete operator-run matched T4 comparison completed on source `d7aab74`; see the [benchmark evidence](performance-evidence.md#python-and-rust-gateway-comparison---completed-t4-run-2026-12-07). Results are descriptive and do not establish a general winner |
| Continuous batching | Implemented through vLLM | T4 experimental evidence; no custom scheduler claim |
| KV-cache behavior | Research implemented | Production-style manager remains open |
| Adaptive placement | Planner/simulator and matched D/B benchmark implemented on `feat/adaptive-placement-benchmarks` | CPU acceptance covers adaptive transitions and comparator diagnostics; T4 validation remains unmeasured and requires separate approval. See [benchmark guide](adaptive-placement-benchmarks.md) |

## Ordered shipments

Capacity calibration correctness maintenance is merged as PR #30. The gateway control protocol, integration, Rust HTTP gateway, streaming, and benchmark shipments are merged as PRs #26-#29. These shipments are complete; subsequent work is listed below. Keep hardware validation separate from implementation and obtain explicit allocation authorization before each paid experiment.

Python retains process and GPU lifecycle authority. Preserve owner epochs/fences, generation pins, dispatch authorization, uncertain-request retention until verified completion or generation retirement, bounded admission, process ownership and cleanup proof. Admission closure during placement drain must allow accepted work to finish. No automatic replay of uncertain dispatch.

## Subsequent experiments

1. Live D/B round-trip and injected activation compensation acceptance completed on merged source `a86de6f`; see the [live placement T4 evidence](performance-evidence.md#live-placement-t4-acceptance---merged-implementation---2026-12-12).
2. After merge and explicit allocation approval, run the matched T4 comparison and publish measured SLO goodput, disruption and resource evidence; benchmark details and current status are in the [benchmark guide](adaptive-placement-benchmarks.md).
3. Profile a reproducible, demonstrated GPU bottleneck.
4. Select a concrete KV-cache memory/admission problem from evidence before management changes.
5. Move orchestration to Rust only for demonstrated benefit with equivalent safety.
6. Define distributed workload/topology requirements before selecting an execution architecture.

Each paid experiment requires Captain's explicit allocation authorization. Separate static serving from adaptive validation, low-rate from saturation measurements, vLLM batching from custom scheduling, cache research from cache management, and CPU microbenchmarks from end-to-end inference performance. Do not claim unmeasured improvement. Track implementation, automated verification, hardware evidence and publication separately rather than a global completion percentage.

