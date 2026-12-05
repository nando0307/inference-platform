//! Local subprocess acceptance client for the Python lifecycle control service.
use num_bigint::BigUint;
use rust_control_plane::admission::{Admission, Outcome};
use rust_control_plane::control_protocol::{Client, Snapshot};
use rust_control_plane::config::ServingConfig;
use rust_control_plane::identity::{ModelId, WorkerId, WorkerIdentity};
use rust_control_plane::routing::Policy;
use serde_json::{json, Value};
use std::future::Future;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("control acceptance failed: {message}");
    std::process::exit(2)
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::sleep(Duration::from_millis(1)),
        }
    }
}

fn build_admission(snapshot: &Snapshot) -> Admission {
    let identities = snapshot.workers.values().map(|worker| WorkerIdentity {
        id: WorkerId(worker.id.clone()),
        model: ModelId(worker.model.clone()),
        host: "local".into(),
        gpu_uuid: "GPU-00000000-0000-0000-0000-000000000001".into(),
        cuda_device: 0,
        max_sequences: 2,
        queue_capacity: 2,
        weight: BigUint::from(1u8),
    });
    Admission::new_unsynchronized(identities, Policy::LeastInflight).unwrap_or_else(|e| fail(e))
}

fn check_status(result: &Value, expected: &str) {
    if result.get("status").and_then(Value::as_str) != Some(expected) {
        fail(format!(
            "unexpected control result for {expected}: {result}"
        ));
    }
}

fn forward(endpoint: &str, model: &str, request_id: &str, eos_token_ids: &[u64], token: &str, prompt_token_ids: &[u64]) -> (u16, usize) {
    let address = endpoint
        .strip_prefix("http://127.0.0.1:")
        .unwrap_or_else(|| fail("Python returned a non-loopback endpoint"));
    let port = address
        .parse::<u16>()
        .unwrap_or_else(|_| fail("invalid endpoint port"));
    let body = json!({
        "model": model,
        "messages": [{"role":"user", "content":"local acceptance"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
        "seed": 0,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "ignore_eos": false,
        "min_tokens": 0,
        "stop_token_ids": eos_token_ids,
        "skip_special_tokens": true,
        "return_token_ids": true,
        "chat_template_kwargs": {"enable_thinking": false},
        "stream": false
    })
    .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap_or_else(|e| fail(e));
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap_or_else(|e| fail(e));
    write!(stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: Bearer {token}\r\nX-Request-ID: {request_id}\r\nContent-Length: {}\r\n\r\n{}",
        body.len(), body).unwrap_or_else(|e| fail(e));
    let mut response = Vec::new();
    stream.take(1_048_577).read_to_end(&mut response).unwrap_or_else(|e| fail(e));
    if response.len() > 1_048_576 { fail("worker response exceeds 1 MiB"); }
    let split = response
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| fail("worker response has no HTTP header terminator"));
    let headers = std::str::from_utf8(&response[..split]).unwrap_or_else(|e| fail(e));
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| fail("invalid HTTP status"));
    let bytes = &response[split + 4..];
    let lengths: Vec<_> = headers.lines().filter_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case("content-length").then_some(value.trim())
    }).collect();
    if lengths.len() != 1 || headers.lines().any(|line| line.split_once(':').is_some_and(|(key, _)| key.eq_ignore_ascii_case("transfer-encoding"))) {
        fail("ambiguous worker HTTP framing");
    }
    let content_length = lengths[0].parse::<usize>().unwrap_or_else(|_| fail("invalid Content-Length"));
    if content_length != bytes.len() {
        fail("worker HTTP body was truncated or ambiguous");
    }
    let value: Value = serde_json::from_slice(bytes).unwrap_or_else(|e| fail(e));
    if status != 200
        || !value.is_object()
        || value.get("error").is_some()
        || value.get("object").and_then(Value::as_str) != Some("chat.completion")
        || value.get("model").and_then(Value::as_str) != Some(model)
        || value.get("id").and_then(Value::as_str)
            != Some(format!("chatcmpl-{request_id}").as_str())
        || value.get("choices").and_then(Value::as_array).is_none_or(|c| c.len() != 1)
        || value.pointer("/choices/0/index").and_then(Value::as_u64) != Some(0)
        || value.pointer("/choices/0/message/role").and_then(Value::as_str) != Some("assistant")
        || value.pointer("/choices/0/message/content").and_then(Value::as_str).is_none()
        || !matches!(value.pointer("/choices/0/finish_reason").and_then(Value::as_str), Some("stop" | "length"))
        || value.pointer("/usage/prompt_tokens").and_then(Value::as_u64) != Some(prompt_token_ids.len() as u64)
        || value.pointer("/usage/completion_tokens").and_then(Value::as_u64).is_none_or(|n| n == 0 || n > 1)
        || value.pointer("/usage/total_tokens").and_then(Value::as_u64) != Some(value.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0) + value.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0))
        || value.pointer("/prompt_token_ids").and_then(Value::as_array).is_none_or(|ids| ids.len() != prompt_token_ids.len() || ids.iter().map(Value::as_u64).collect::<Option<Vec<_>>>().as_deref() != Some(prompt_token_ids))
    {
        fail("worker response failed the local completion contract");
    }
    (status, bytes.len())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 7 {
        fail("usage: control-acceptance SOCKET CONFIG_SHA CONFIG_PATH WORKER MODEL MODE");
    }
    let socket = Path::new(&args[1]);
    let config_sha = args[2].clone();
    let config = ServingConfig::load(&args[3]).unwrap_or_else(|e| fail(e));
    let worker_id = args[4].clone();
    let model = args[5].clone();
    let mode = &args[6];
    let instance = "0123456789abcdef0123456789abcdef".to_owned();
    let (mut client, snapshot) =
        Client::connect(socket, instance, config_sha).unwrap_or_else(|e| fail(e));
    if mode == "owner-probe" {
        println!("connected to an available lifecycle owner");
        return;
    }
    let admission = build_admission(&snapshot);
    client.synchronize(&snapshot).unwrap_or_else(|e| fail(e));
    admission.synchronize(&snapshot).unwrap_or_else(|e| fail(e));
    let mut last_sequence = snapshot.sequence.parse::<u64>().unwrap_or_else(|e| fail(e));
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    client.ping().unwrap_or_else(|e| fail(e));
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    let request_id = if mode == "failure" {
        "ffffffffffffffffffffffffffffffff"
    } else {
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    };
    let worker = snapshot
        .workers
        .get(&worker_id)
        .unwrap_or_else(|| fail("worker missing from snapshot"));
    if worker.model != model {
        fail("worker model mismatch");
    }
    let configured_worker = config.workers.iter().find(|w| w.id == worker_id && w.model == model).unwrap_or_else(|| fail("worker missing from config"));
    let reservation = admission
        .reserve(&ModelId(model.clone()))
        .unwrap_or_else(|e| fail(e));
    let generation = reservation.generation().0.to_string();
    let identity = json!({"worker": worker_id, "request": request_id, "generation": generation});
    check_status(
        &client
            .command("pin", identity.clone())
            .unwrap_or_else(|e| fail(e)),
        "pinned",
    );
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    let prepared = client
        .command(
            "prepare",
            json!({
                "worker": worker_id,
                "request": request_id,
                "generation": generation,
                "model": model,
                "messages": [{"role":"user", "content":"local acceptance"}],
                "max_tokens": 1
            }),
        )
        .unwrap_or_else(|e| fail(e));
    check_status(&prepared, "prepared");
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    let record = prepared.get("prepared").unwrap_or_else(|| fail("missing preparation record"));
    let prompt_token_ids = record.get("prompt_token_ids").and_then(Value::as_array).unwrap_or_else(|| fail("missing prepared prompt token IDs")).iter().map(|v| v.as_u64().filter(|n| *n <= u32::MAX as u64).unwrap_or_else(|| fail("invalid prepared prompt token ID"))).collect::<Vec<_>>();
    let eos_token_ids = record.get("eos_token_ids").and_then(Value::as_array).unwrap_or_else(|| fail("missing prepared EOS IDs")).iter().map(|v| v.as_u64().filter(|n| *n <= u32::MAX as u64).unwrap_or_else(|| fail("invalid prepared EOS ID"))).collect::<Vec<_>>();
    if prompt_token_ids.len() != 1 || record.get("prompt_tokens").and_then(Value::as_u64) != Some(1)
        || eos_token_ids.is_empty() || eos_token_ids.windows(2).any(|pair| pair[0] >= pair[1])
        || ["formatted_prompt_sha256", "chat_template_sha256"].iter().any(|key| record.get(*key).and_then(Value::as_str).is_none_or(|digest| digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())))
    { fail("invalid preparation record"); }
    let endpoint = prepared.get("endpoint").and_then(Value::as_str).unwrap_or_else(|| fail("missing endpoint"));
    if endpoint != configured_worker.endpoint { fail("worker endpoint differs from config"); }
    let token = std::env::var(&configured_worker.service_token_env).unwrap_or_else(|_| fail("missing worker token"));
    block_on(reservation.wait_ready()).unwrap_or_else(|e| fail(e));
    let mut reservation = reservation;
    reservation
        .mark_possible_dispatch()
        .unwrap_or_else(|e| fail(e));
    check_status(
        &client
            .command("authorize_dispatch", identity.clone())
            .unwrap_or_else(|e| fail(e)),
        "authorized",
    );
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    if mode == "failure" {
        // Exit after the authorization boundary without forwarding or releasing either owner.
        std::process::exit(23);
    }
    let (status, body_bytes) = forward(endpoint, &model, request_id, &eos_token_ids, &token, &prompt_token_ids);
    let completed = client.command("complete", json!({
        "worker": worker_id,
        "request": request_id,
        "generation": generation,
        "outcome": "completed",
        "evidence": {"kind":"json_eof", "status": status, "request": request_id,
                     "model": model, "body_bytes": body_bytes, "parser_outcome":"valid_terminal"}
    })).unwrap_or_else(|e| fail(e));
    check_status(&completed, "released");
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    if !reservation.release_verified(Outcome::Completed) {
        fail("Rust reservation did not settle");
    }
    if client.command("pin", identity.clone()).is_ok() {
        fail("settled request ID was reused in the same control session");
    }
    let retired = client
        .command(
            "retire",
            json!({"worker": worker_id, "generation": generation}),
        )
        .unwrap_or_else(|e| fail(e));
    check_status(&retired, "retired");
    if retired.get("next_generation").and_then(Value::as_str) != Some("1") {
        fail("Python did not acknowledge the proven next generation");
    }
    admission
        .apply_control_events(client.take_events(), &mut last_sequence)
        .unwrap_or_else(|e| fail(e));
    let (admission_state, _) = admission.snapshot();
    let retired_worker = admission_state
        .0
        .get(&WorkerId(worker_id.clone()))
        .unwrap_or_else(|| fail("retired worker disappeared from admission"));
    if retired_worker.generation.0 != 1
        || retired_worker.state != rust_control_plane::identity::WorkerState::Stopped
    {
        fail("Rust admission did not consume Python's retirement event");
    }
    check_status(
        &client
            .command("close", json!({}))
            .unwrap_or_else(|e| fail(e)),
        "closed",
    );
    println!("completed request {request_id} with verified JSON EOF");
}
