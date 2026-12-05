# Rust HTTP gateway

The Rust gateway is an explicit, single-host option for non-streaming and
streaming chat completions. Python remains the default gateway and owns model processes,
tokenizers, generation identity, health and retirement. Rust owns its HTTP
listener, admission, forwarding and response delivery. The v1 control protocol
is described in [gateway-control-protocol.md](gateway-control-protocol.md).

## Requirements and configuration

Use Linux or macOS with Unix peer-credential support, a validated local managed
worker config, the same config file for both processes, and one service UID.
Worker origins must be numeric HTTP loopback addresses. Configured worker token
environment variables must be available to the Rust process. Keep the control
socket inside a new owner-only directory (`0700`); the Python service creates a
`0600` socket there. Do not use placeholder GPU UUIDs as a runtime config.

Install the repository dependencies and start the Python lifecycle service in
one terminal. Replace the config path with the same validated local config you
will give the Rust process:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -m 700 -p /tmp/inference-control
export MULTI_GPU_CONFIG=/absolute/path/serving.json
export INFERENCE_CONTROL_SOCKET=/tmp/inference-control/control.sock
export WORKER_SMALL_0_TOKEN='small-worker-service-token'
export WORKER_LARGE_0_TOKEN='large-worker-service-token'
.venv/bin/uvicorn src.model_router:app --host 127.0.0.1 --port 8000 --workers 1
```

Use the `WORKER_*_TOKEN` names declared by your config. If `INFERENCE_API_TOKEN`
is set for the Rust gateway, use the same value in the client request. Do not
put credentials in the config or command line.

Build and start Rust in a second terminal, passing the exact same serving config
and socket paths:

```sh
cargo run --locked --release --manifest-path rust-gateway/Cargo.toml -- \
  --config /absolute/path/serving.json \
  --control-socket /tmp/inference-control/control.sock \
  --bind 127.0.0.1:8001
```

Rust binds its loopback listener before synchronizing the Python snapshot, but
does not accept HTTP until synchronization and lifecycle events are applied.
Startup fails closed on missing credentials, config mismatch, unsafe socket
ownership, or an invalid control peer.

## Send a request and inspect state

```sh
curl --fail-with-body http://127.0.0.1:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -H "authorization: Bearer $INFERENCE_API_TOKEN" \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":32}'

curl -i http://127.0.0.1:8001/health
curl -i http://127.0.0.1:8001/ready
curl -s http://127.0.0.1:8001/metrics \
  -H "authorization: Bearer $INFERENCE_API_TOKEN" | python3 -m json.tool

curl -N --fail-with-body http://127.0.0.1:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -H "authorization: Bearer $INFERENCE_API_TOKEN" \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":32,"stream":true}'
```

If no public token is configured, omit the authorization header. Health and
readiness are unauthenticated. The metrics JSON includes Python lifecycle
state, Rust active and queued reservation counts, uncertain ownership, bounded
latency and queue-wait samples, and verified token totals. GPU utilization is
reported as unavailable because the control protocol does not supply a live GPU
sample. Its `streaming` section distinguishes started streams, ownership
settlements, response bodies where Rust produced a complete successful terminal
sequence, client disconnects, slow consumers, upstream validation failures,
service timeouts, and control failures. A terminal-sequence body count is a
gateway observation; it does not prove that the client application consumed
every byte. First-content samples are absent for streams with no nonempty text.

Streaming uses the same endpoint, authorization, reservation, Python pin and
preparation, FIFO admission, and dispatch authorization as JSON completions.
The gateway validates each worker SSE event and sends newly constructed text
chunks as they arrive. It requires final usage counts, a valid finish reason,
`[DONE]`, and normal HTTP framing completion. It acknowledges verified
`sse_eof` evidence with Python and releases Rust admission before sending the
successful finish, usage, and `[DONE]` frames to the client. Requests without
`stream:true` retain the JSON response path.

If validation fails after HTTP 200 begins, the gateway sends a sanitized SSE
error when the client is writable and closes without `[DONE]`. Before the
stream starts, failures use the existing JSON error envelope. Slow consumers
are bounded to eight queued frames and a 512 KiB queue; when delivery stalls,
the gateway stops delivering but continues validating and settling the worker
response within the original service deadline. Client disconnection after
dispatch also does not cancel the worker request. Ambiguous completion retains
uncertain ownership for operator recovery.

No keepalive frames, replay, automatic retirement, remote workers, automatic
restart, or adaptive placement are implemented. The Python gateway remains the
default, and Rust must be launched explicitly.

## Uncertain ownership and rollback

After possible dispatch, a transport error, malformed response, client loss, or
lost completion acknowledgement leaves the reservation owned. The gateway
reports the uncertain count in `/metrics`; it does not retry or retire a worker
because a request failed. Only Python's authoritative proven retirement event
clears uncertain reservations for that generation. Investigate the Python
lifecycle journal and worker state before requesting retirement through the
existing Python lifecycle operator path.

On shutdown, send SIGINT or SIGTERM to Rust first. It stops admission, waits for
in-flight work, and asks Python to retire unresolved generations within one
bounded shutdown window. A nonzero Rust exit means cleanup could not be proven;
keep the Python owner running and use the lifecycle recovery procedure before
restarting traffic. Once Rust exits cleanly, stop the Python service. To roll
back to Python HTTP, start a fresh Python process without
`INFERENCE_CONTROL_SOCKET` and send clients to its loopback HTTP port.

## Automated acceptance and limitations

`python -m unittest tests.test_rust_gateway_http_e2e` starts the real Python
lifecycle server, controlled worker subprocesses, the Rust binary, and TCP
clients. It covers JSON requests for both models, schema and authentication,
invalid worker output and recovery, disconnect during preparation, incremental
stream delivery, delayed completion acknowledgement, and sanitized failure
without `[DONE]`. Rust unit tests cover strict JSON, defaults, numeric
constraints, duplicate keys, unknown fields, Unicode message bounds, SSE
framing, split UTF-8, terminal ordering, and usage validation. CI runs the
subprocess suite with the Rust tests, formatting, and Clippy with warnings
denied.

This local acceptance uses controlled CPU HTTP workers. It validates lifecycle
and HTTP ownership behavior, not vLLM, T4 hardware, GPU utilization,
performance, saturation, or production readiness. No paid GPU allocation or
performance comparison is part of this feature.
