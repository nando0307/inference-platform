# Local gateway control protocol proposal

Status: contract-first proposal, version 1. This document must merge and its
acceptance scenarios must be implemented before a separate integration PR can
enable a Rust gateway. This shipment contains no listener, codec, runtime switch,
or migration. Today's Python admission and optional stateless Rust selector are
unchanged. This proposal covers one host with Python-managed local workers only.

## Authority and safety invariants

Python owns worker engines, tokenizer preparation, process groups, GPU locks,
health evidence, lifecycle journaling and proven generation retirement through
`WorkerLifecycle`. Rust owns HTTP request handling, selection, admission credits,
bounded FIFO queues, reservation ownership and upstream forwarding through
`Admission`. Neither side independently restarts or replays a request. Python
retains placement control; this protocol exposes no placement mutation command.

A request can dispatch only with both an active Rust reservation and a current
Python generation pin. Once dispatch is possible, both resources remain owned
until verified upstream completion or proven generation retirement. Cancellation,
client loss, a control timeout and an upstream socket closing are not themselves
proof of completion. Rust never treats a lost reply as permission.

Python is the sole authority for lifecycle epoch and worker generation. Rust
must not advance a generation because of a health timeout or a local counter.
Same-generation readiness must not revive revoked dispatch authority. Unknown
state always closes new admission and dispatch until reconciled.

## Transport and limits

Use a single full-duplex Unix-domain `SOCK_STREAM` connection. Python listens in
a per-run directory owned by the service UID with mode `0700`; the socket has
mode `0600`. Both peers run as that UID and verify peer UID using the platform's
peer-credential facility. A platform without that facility is unsupported in
v1. Do not follow symlinks, unlink an existing socket, or reuse a directory owned
by another run. A supervisor provides the exact socket path to both processes.
No TCP listener, remote worker, public control endpoint or bearer API credential
is involved. Possession of the service UID is the trust boundary.

Each frame is a four-byte unsigned big-endian byte length followed by exactly
that many bytes of UTF-8 JSON. Length must be 1 through 1,048,576 inclusive.
Reject invalid UTF-8, duplicate keys at any depth, non-object roots, unknown
fields, unknown message types, nonfinite numbers and invalid types. Read partial
headers and bodies without assuming socket reads preserve frames. EOF during a
frame, malformed input or a bound violation closes the connection and fences
ownership. No resynchronization is attempted.

Identifiers are nonempty UTF-8 strings of at most 256 bytes without control
characters. Session, epoch and instance IDs are 32 lowercase hexadecimal
characters generated with cryptographic randomness. All protocol counters and
generations are decimal strings matching `0|[1-9][0-9]*`, bounded to unsigned
64-bit values, to avoid JSON numeric precision differences. Counters start at
one except worker generations, which may be zero. Exhaustion closes admission
and requires operator recovery; wrapping is forbidden.

At most 256 commands may await replies; each side has an outbound queue bounded
by 256 frames and 8 MiB in aggregate, including a frame currently being written.
Never drop a control message under pressure. Queue overflow fences the session.
At most 1,024 workers and 65,536 live requests are supported; configured aggregate
active plus queue capacity must fit the request bound before ownership transfer.
IDs and metadata must also fit one frame. Preparation input and reply exceeding
the frame limit are rejected before authorization, never truncated.

## Handshake, identity and synchronization

The first frame, within five seconds of connection, is:

```json
{"type":"hello","version":1,"instance":"0123456789abcdef0123456789abcdef","config_sha256":"<64 lowercase hex>"}
```

There is exactly one supported version; no downgrade. The config digest is
SHA-256 of the exact validated UTF-8 serving-config file bytes supplied to both
processes, including whitespace. Both sides must validate the same schema and
all referenced model/tokenizer revisions. Configuration changes require a new
quiescent session; no hot membership change is supported in v1. Current live
placement integration must therefore remain disabled for this first integration.

Python validates credentials, version, digest and all limits before calling
`WorkerLifecycle.acquire(instance, native=False)`. That call must atomically
verify quiescence and fence Python admission. It fails if another owner or any
unresolved pins exist. The wire session maps to the actual in-process
`OwnerLease`; never reconstruct a lease from serialized fields or expose its
private token. A failed handshake must not transfer ownership.

Python replies with `welcome`, containing version, instance echo, random
`session`, lifecycle `epoch`, owner `fence`, config digest and initial `snapshot`.
Every post-handshake message carries `session`, `epoch` and `fence`; mismatch is
session-fatal. There is no resumption and a disconnected session is never reused.

A snapshot contains a `sequence` and each configured worker's ID, exact model ID,
current generation, lifecycle state, `accept_new`, `allow_accepted_dispatch`,
quarantine flag and retirement records. Identity/capacity comes from the validated
config. Lifecycle state is one of `starting`, `ready`, `draining`, `unavailable`,
`stopped`, `cleanup_failed`. Retirement records name old and next generation and
assert Python's process-group termination proof, not merely a requested stop.

Rust initializes an empty Admission registry from this snapshot, including
Python's actual generations; today's zero-initialized registry is insufficient.
Rust sends `synchronized` with the snapshot sequence; Python acknowledges before
Rust accepts HTTP traffic. Python serializes snapshot creation, ownership transfer
and subsequent lifecycle events so no change can fall between them. Events use
contiguous incrementing sequences, carry complete state for the changed worker,
and are applied before later replies on the same connection. A gap, duplicate
sequence, regression or impossible transition is fatal. No speculative snapshot
repair is allowed while requests remain owned.

## Admission close and accepted drain

`accept_new=false` prevents selection and new pins. It does not cancel previously
accepted reservations or queued requests. During graceful placement-style drain,
`allow_accepted_dispatch=true` lets already pinned requests prepare, progress FIFO
and dispatch in their original generation. Python acknowledges admission closure
with its event sequence; any later pin is rejected, and an in-flight pin reply is
ordered relative to that event. Only successful pins preceding closure qualify.

Health loss, quarantine, lifecycle stop and manager shutdown set both flags false:
queued unexecuted requests fail; active unexecuted requests cannot authorize;
possibly dispatched requests retain ownership. Flags cannot reopen in the same
generation after revocation. Graceful drain waits for accepted pins to finish
before stopping; a bounded forced stop instead uses proven retirement.

Current Rust `set_state(non-Ready)` fails queues and `dispatchable()` requires
Ready, while Python `_can_finish` preserves accepted placement work. Integration
must introduce separate admission eligibility and accepted-dispatch authority;
mirroring `draining` to today's Rust state violates this contract. Python's
`draining` collection for forced lifecycle cleanup must not be confused with a
worker's graceful placement-draining state.

## Commands and request state

After synchronization, Rust sends `command` frames with `op` (strictly increasing
per session), `name`, and command-specific `args`. Python sends exactly one
`reply` with the same op/name and either `result` or `error`. Each request command
includes `request`, `worker` and `generation`. Request IDs are random 32-character
hex strings, unique for the lifetime of the session, separate from Rust numeric
reservation IDs and worker generations. Unknown fields or wrong envelopes are
fatal. The following is the complete v1 operation set:

| Operation | Arguments beyond request identity | Successful result and effect |
| --- | --- | --- |
| `pin` | None | Creates Python pin after Rust reservation; returns `pinned`; an already-live request ID returns `request_conflict`. |
| `prepare` | Exact `model`, validated `messages`, `max_tokens` | Returns `prepared` with preparation record described below and loopback worker endpoint from config. |
| `authorize_dispatch` | None | Returns `authorized` after synchronously recording possible execution. |
| `release_unexecuted` | Outcome: `failed`, `canceled`, or `timeout` | Removes only a never-authorized pin; returns `released`. |
| `complete` | Outcome and completion evidence described below | Validates identity/evidence, removes authorized pin and returns `released`. |
| `retire` | Worker and expected generation only; no request | Closes both eligibility flags, performs bounded lifecycle drain/stop and returns old/next generation only after retirement event. |
| `ping` | None; no request identity | Returns `pong`; conveys no readiness or completion evidence. |
| `close` | None; no request identity | Succeeds only after all pins settle; fences owner and closes connection. |

Messages follow the existing validated chat message schema; Python checks exact
model identity and integer `max_tokens` in 1..512, then enforces the 2,048-token
combined context budget. Preparation record fields are exactly `prompt_tokens`
(nonnegative integer), `prompt_token_ids` (array of nonnegative integer token IDs,
length equal to prompt_tokens), `formatted_prompt_sha256` and
`chat_template_sha256` (64 lowercase hex), and `eos_token_ids` (nonempty sorted
array of nonnegative integer IDs). Each token ID fits unsigned 32 bits. Counts
are JSON integers bounded by 2,048; large protocol counters remain strings.

Python validates the configured worker endpoint as a numeric loopback origin
before returning it in `prepare`; hostname-based origins (including `localhost`),
non-loopback IPs, credentials, paths, queries and fragments are rejected. Rust
builds the worker POST `/v1/chat/completions` from the validated original
chat request and the existing gateway's fixed generation parameters: `n=1`,
`seed=0`, `top_k=-1`, `min_p=0`, presence/frequency penalties zero,
`repetition_penalty=1`, `ignore_eos=false`, `min_tokens=0`,
`stop_token_ids=eos_token_ids`, `skip_special_tokens=true`,
`return_token_ids=true`, and `chat_template_kwargs={"enable_thinking":false}`.
Streaming adds `stream_options={"include_usage":true}`. No caller override of
these fixed fields is permitted. The implementation must preserve current
request validation and worker response validation, including tokenizer/count
checks. Preparation records are not executable arbitrary JSON payloads.

No arbitrary URL or authorization header may be supplied by Rust. Python returns
only the configured loopback endpoint. Rust disables environment proxy discovery
(`trust_env=false` or equivalent), never follows HTTP redirects, and scopes each
worker credential to that exact configured scheme/host/port origin and fixed
completion path. A redirect response is uncertain completion, never permission
to contact its Location target. The gateway obtains worker credentials
from its existing worker service-token environment mapping. Credentials never
cross control messages or enter logs. The integration PR must verify this exact
schema and fixed forwarding mapping against the pinned engine before codecs;
changes require an explicit contract revision.

Rust reserves and immediately pins before any await that could dispatch or
prepare. Pin rejection releases its unexecuted reservation without committing
forwarding. Preparation may run while queued; authorization requires preparation
success and an active Rust FIFO slot. Python rechecks owner, pin, generation and
accepted-dispatch authority after asynchronous preparation and at authorization.
Duplicate preparation never starts a second tokenizer operation.

Immediately before sending authorization, Rust calls `mark_possible_dispatch()`.
Python sets its matching flag before replying. Rust forwards at most once and
only after receiving `authorized`, checking that no intervening event revoked
its reservation. If forwarding is then abandoned, conservative ownership still
applies. No authorization rejection permits rollback of Rust's possible-dispatch
marker, including `already_authorized` or a rejection received after revocation.
V1 provides no negative execution proof. Any rejected or ambiguous authorization
therefore retains Rust capacity until proven generation retirement; Python may
remove a never-authorized pin at disconnect without changing that rule. No bytes,
including HTTP headers, may reach the worker beforehand.

## Verified completion

Rust continues reading the upstream after client disconnect where feasible.
`complete` is a trusted assertion from the service-UID gateway, with evidence
`kind`, HTTP status, exact model/request correlation, upstream body-byte count,
and parser outcome. Python validates the assertion's schema and matching pin;
it cannot independently observe Rust's HTTP connection. A buggy or compromised
same-UID gateway is outside this protocol's trust boundary.

For a non-streaming response, evidence kind `json_eof` requires a successful 2xx
response, complete HTTP body according to HTTP framing, normal upstream EOF/end
of message, exactly one parsed valid chat-completion JSON value, exact model,
expected single choice with valid terminal finish reason, and valid usage. No
trailing bytes except JSON whitespace are accepted. For streaming, kind
`sse_eof` requires successful 2xx, well-formed UTF-8 SSE, valid correlated chunks,
a terminal finish reason for the expected choice, exactly one `[DONE]`, no events
after `[DONE]`, and normal HTTP end of message. A `[DONE]` followed by a broken or
truncated HTTP body does not qualify. Streaming usage is validated when present;
it is not invented when absent. Normal HTTP end of message means HTTP framing
completion, not necessarily TCP connection close on a persistent connection.

Only `completed` is a valid complete outcome in v1. Non-2xx, malformed JSON,
invalid SSE, inference error events, incorrect identity, absent terminal markers,
read failure, ambiguous HTTP framing, cancellation and timeout are uncertain.
Even an apparently complete error response is not v1 termination evidence.
Retain reservation and pin until generation retirement; never call
`release_verified` merely to unblock the queue. Rust first obtains Python's
completion acknowledgement, then releases its reservation exactly once. Lost
completion acknowledgement is uncertain and closes the session; do not guess
whether the pin was removed.

## Deadlines, errors and idempotency

Use local monotonic elapsed time; never transmit wall-clock deadlines. Handshake
and each ordinary command/reply have a five-second deadline including queuing.
Preparation has 30 seconds; retirement has 60 seconds; a partial frame must finish
within five seconds. Request service deadline is 120 seconds from Rust admission,
including queue and preparation, without resetting after progress. Engines must
retain their existing finite output/context limits. Idle sessions send ping every
five seconds and fail after a missing reply for five seconds. These are v1 fixed
limits; changing them requires a reviewed contract revision.

A command timeout closes the session because the mutation may have committed.
A request deadline before authorization releases unexecuted ownership if its
release acknowledgement arrives; after possible authorization it stops client
delivery and retains capacity. Any eventual verified completion may still settle
that request. Cleanup exceeding retirement's deadline leaves the worker
quarantined/cleanup_failed; it does not manufacture retirement. Shutdown stops
admission immediately and attempts settlement/retirement within 60 seconds;
unproven cleanup remains recorded for existing lifecycle recovery.

Error objects contain `code` and bounded sanitized `message` (at most 1,024 UTF-8
bytes); no traceback, prompts, prepared payloads, credentials or process IDs.
Codes are `invalid_request`, `unknown_worker`, `model_mismatch`, `stale_generation`,
`not_ready`, `request_conflict`, `not_prepared`, `already_authorized`,
`preparation_failed`, `unproven_completion`, `cleanup_failed`, `busy` and
`session_invalid`. Validation/conflict errors have no new authorization effect.
Preparation failure removes its unexecuted pin, as current lifecycle code does;
Rust releases the unexecuted reservation. Other request errors preserve existing
ownership unless explicitly described above. `session_invalid`, malformed
messages and transport/bound/deadline failures fence the session.

V1 forbids command retries and op reuse, even with identical arguments. Duplicate
or decreasing op is fatal; no replay cache is required. Request IDs may never be
reused. To enforce this with bounded memory, cap a session at 1,000,000 successful
pins, retain settled request IDs until orderly rotation, stop new admission at
the cap and rotate only after all ownership settles. A pin for a request ID
that is already live returns `request_conflict`, even if the identity matches;
conflicting identity also returns `request_conflict`. The failed pin creates no
ownership, so its caller releases the unexecuted Rust reservation. Retries are
forbidden, so duplicate pins are never successful. Repeated release/complete with
a new op for an already settled matching identity returns `released` without
another capacity/counter change, using retained tombstones. Conflicting settled
identity/evidence returns `request_conflict`. Duplicate authorization returns
`already_authorized`, never another permission. Unrecognized request IDs cannot
be completed or released successfully. Retirement with a new op may observe an
already proven retirement and return its original result without another stop
or generation increment; a different expected generation is stale.

On session loss Python calls `disconnect(lease)`: remove unexecuted pins,
quarantine workers with possibly dispatched pins and invalidate the owner fence.
Rust stops accepting, fails client delivery, and never recycles uncertain capacity
into another session. A new owner cannot acquire while unresolved pins remain.
Operator-controlled lifecycle recovery must prove cleanup before a fresh
snapshot/session; connection recovery does not restart workers or replay traffic.

## Worked failure traces

1. Rust reserves R and Python pins P. A client cancels during queue wait. Rust
   sends release_unexecuted, gets released and releases R. If the reply is lost,
   the session fences; Python disconnect removes any unexecuted P. No worker
   request was forwarded.
2. Rust marks R possible, sends authorization, and Python marks P possible. The
   reply disappears. Rust sends no worker request but cannot prove whether its
   forwarding state was reached elsewhere. Session loss quarantines P's worker;
   R/P are held until Python proves retirement. No retry chooses another replica.
3. A client disconnects after content arrives. Rust consumes valid SSE through
   terminal finish, DONE and normal framed EOF. Python acknowledges complete and
   R releases. If EOF is truncated or DONE missing, R/P remain until retirement.
4. Worker health fails while preparation awaits. Python publishes dispatch
   revocation; late preparation cannot revive P. Rust fails queued unexecuted
   work. Already authorized requests remain owned through cleanup; only the
   retirement event advances generation and clears old capacity.
5. A graceful drain closes new admission while a pinned request is queued.
   Later requests cannot pin. The accepted request advances FIFO, prepares and
   authorizes in the same generation. Stop starts only after its verified release,
   or explicit bounded forced retirement fences all accepted dispatch first.
6. Python restarts with a new epoch while Rust holds an old reply. That reply
   cannot match any new session. GPU journals and locks gate Python recovery;
   neither numeric generation equality nor an open worker port establishes safety.

## Integration acceptance gate

A later implementation PR must demonstrate these scenarios through real local
Python/Rust subprocesses, Unix sockets and controlled HTTP worker processes,
without GPUs. Unit state tests alone do not satisfy the gate:

- Every frame boundary split, multiple frames per read, malformed UTF-8/JSON,
  duplicate keys, oversized/slow frames, wrong UID and bounded writer pressure.
- Version/config mismatch, ownership contention, nonquiescent transfer, stale
  epoch/fence, nonzero initial generations and lifecycle event sequence gaps.
- Saturation, exact-model routing, FIFO promotion, preparation failure and cancel
  at each await; counters and reservations settle once and never exceed capacity.
- Admission close preserves accepted queued work, while health loss revokes it;
  concurrent pin/close ordering and late preparation cannot regain authority.
- Non-numeric-loopback or otherwise invalid configured endpoints are rejected
  before Python returns them; numeric loopback endpoints are accepted. Redirect
  responses never send a second request or credentials to a target; configured
  HTTP(S)_PROXY/ALL_PROXY variables never intercept worker traffic.
- Lost authorization reply, rejected/duplicate authorization, worker disconnect, client
  disconnect, request timeout and gateway death never replay or release uncertain
  work. Rejected authorization never rolls back possible-dispatch ownership.
  No HTTP worker bytes precede the one successful authorization.
- Valid complete JSON and SSE settle; truncated framed bodies, trailing JSON,
  missing/duplicate DONE, post-DONE events, invalid finish/model/usage, non-2xx
  and engine errors retain ownership. Lost complete reply fences the session.
- Cleanup failure retains quarantine and blocks owner replacement; successful
  process-group proof retires once, fences old health results and initializes
  the new generation unroutable until independently ready.
- Graceful close, cap-triggered rotation, duplicate releases, mismatched tombstones,
  generation/op exhaustion and process interruption preserve the same invariants.

Before runtime integration, verify the preparation/forwarding schema and
completion parser against the pinned worker implementation, implement explicit
Admission generation initialization and split eligibility, and retain the current
Python gateway as the default. No benchmark claim, deployment, GPU validation or
rollout is authorized by this document.
