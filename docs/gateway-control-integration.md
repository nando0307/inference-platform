# Gateway control integration

Status: implemented as a local v1 control client and acceptance harness. The
Python gateway remains the default request path. The separate, explicit Rust
HTTP listener for JSON and SSE completions is documented in
[rust-gateway-http.md](rust-gateway-http.md); it does not enable a default
backend migration.

## Runtime boundary

Set `INFERENCE_CONTROL_SOCKET` to a new path inside a service-owned `0700`
directory and `MULTI_GPU_CONFIG` to the exact validated config file. In local
managed-worker mode, the Python app starts its Unix socket after workers are
ready. The socket is `0600`, accepts only same-UID peers, checks the config
SHA-256, transfers lifecycle ownership, and fences Python HTTP admission. Keep
the normal Python gateway path by leaving `INFERENCE_CONTROL_SOCKET` unset.

The Rust `control_protocol::Client` validates the socket file and same-UID peer,
performs the v1 handshake, acknowledges Python's initial snapshot, and enforces
session, epoch, fence, operation, and contiguous event-sequence correlation.
Callers initialize `Admission` from that snapshot and apply each buffered event
before processing the next command result. A transport timeout or protocol
failure invalidates the connection; callers must not replay an operation.
An idle owner must call `Client::ping` at least every five seconds.

## Request ownership sequence

1. Rust reserves local admission capacity and sends `pin` with the selected
   worker and Python's generation.
2. Rust asks Python to prepare the exact model/messages, then waits for the
   reservation's FIFO slot.
3. Rust marks possible dispatch before it requests Python authorization.
4. Only a successful authorization permits one POST to the configured numeric
   loopback worker origin. The Rust client does not discover proxies or follow
   redirects.
5. Rust validates the complete JSON response and sends correlated completion
   evidence. It releases the reservation only after Python acknowledges it.
6. Uncertain post-authorization failures keep both sides' capacity owned until
   proven generation retirement. A socket disconnect alone does not free it.

## Local acceptance coverage

Run `python3 -m unittest tests.test_gateway_control_e2e` from the repository
root. It starts a Python subprocess with the real `MultiWorkerManager`,
`WorkerLifecycle`, and `ControlServer`; that service starts controlled HTTP
worker subprocesses. A Rust subprocess then synchronizes admission, pins and
prepares a request, authorizes exactly one forwarding attempt, validates the
response, completes it, consumes ordered drain/retirement events, and rejects
request-ID reuse. A second run exits after authorization. The test confirms the
worker received no HTTP request, a replacement owner is blocked while the pin is
uncertain, and successful process-group cleanup retires the generation and
clears the pin.

This harness validates loopback protocol and lifecycle behavior without GPUs.
It does not measure inference performance, validate vLLM/T4 behavior, implement
SSE forwarding, or claim a production Rust gateway is deployable.
