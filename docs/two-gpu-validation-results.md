# Two-T4 hardware run record

The operator ran these placements on Modal. Saved Volume evidence and local finalized summaries were reviewed on 2026-12-03. Each run passed model readiness, the four two-model integration tests, all eight protocol cases, runtime GPU ownership, traffic telemetry, process cleanup, and confirmed provider termination. Each local finalized summary reports `completed`.

| Placement | Run ID | Tested repository commit | Result |
| --- | --- | --- | --- |
| A | `20261203T211551Z-96a0b6d7` | `bca3a2573e3881e55341368df5fa53de9a12d4ec` | Passed |
| B | `20261203T215330Z-ce4f9f2f` | `0f8787d161ea643f865d95bfdc4184ffb1ab4d60` | Passed |
| C | `20261203T220157Z-54de70c2` | `0f8787d161ea643f865d95bfdc4184ffb1ab4d60` | Passed |
| D | `20261203T213807Z-57a753a5` | `0f8787d161ea643f865d95bfdc4184ffb1ab4d60` | Passed |

A was tested before the shared-GPU initialization fix. Its workers occupy separate GPUs; B, C, and D were tested after startup on each physical GPU was serialized and their shared small/large memory budgets were set to 40%/50%. A has not been rerun on that later commit. These are observations of the listed commits and configurations, not a claim that every placement was tested on one final PR head.

All runs used two Tesla T4s and the pinned vLLM 0.33.0 image recorded by the runner. D placed both models on one GPU with the other GPU idle. B and C exercised small-model and large-model replicas respectively. Case 8 stopped the selected worker and checked expected availability and the other model's continued operation. Graceful gateway shutdown and provider termination were separately confirmed.

Evidence is retained on Modal Volume `inference-two-gpu-validation-evidence` under `<run_id>/summary-v1.json` and `<run_id>/protocol.json`. The Volume summary deliberately remains `pending`; the final provider-confirmed `completed` summary is local at `two-gpu-validation-results/<run_id>/summary-v1.json` in the operator's recovery checkout. Preserve these local summaries together with the Volume artifacts. Raw artifacts are not committed because they include detailed runtime process metadata.

The copied-source bundle hashes in the summaries are:

| Placement | Source bundle SHA-256 |
| --- | --- |
| A | `3c8421a8c92824686a6262358f393b62523653de56c098f4acdd841e6f313e08` |
| B | `d267f7749bbdd5edc353424cf79f0b2251763efad79df1c2a9a0a3ef1d8a8a65` |
| C | `2a949e474375a2df611e898d554340d110a7fb2ba680720bd60506e5571c4696` |
| D | `236664e6b25f259a541ec660ba1ab848bf8161aecacb6a332c48f9380073270e` |

These runs validate static serving layouts. They do not validate live adaptive placement transitions or establish an adaptive SLO goodput improvement; see the [live adapter guide](live-placement-adapter.md) for its separate validation status. The matched static-versus-adaptive benchmark implementation and CPU acceptance are documented in the [benchmark guide](adaptive-placement-benchmarks.md); measured T4 results remain outstanding. PR review, no-mistakes verification, and CI remain publication requirements.
