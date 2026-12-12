use crate::{api::ChatRequest, config::WorkerEndpoint};
use bytes::Bytes;
use futures_util::StreamExt;
use reqwest::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    redirect::Policy,
    Client,
};
use serde_json::{json, Value};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

pub const MAX_RESPONSE: usize = 1_048_576;
pub const MAX_PUBLIC_SSE_FRAME_BYTES: usize = 65_536;
pub const PUBLIC_QUEUE_STALL: Duration = Duration::from_secs(5);
#[derive(Debug)]
pub struct Prepared {
    pub prompt_tokens: u64,
    pub prompt_ids: Vec<u64>,
    pub eos_ids: Vec<u64>,
    pub endpoint: String,
}
#[derive(Debug)]
pub struct Verified {
    pub response: Value,
    pub body_bytes: usize,
    pub status: u16,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}
#[derive(Debug)]
pub struct StreamVerified {
    pub body_bytes: usize,
    pub status: u16,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub terminal_frames: Vec<String>,
    pub first_content_ms: Option<u64>,
    pub client_disconnected: bool,
    pub slow_consumer: bool,
}
#[derive(Debug)]
pub struct StreamFailure {
    pub started: bool,
}
pub struct StreamDelivery<'a> {
    pub start: &'a mut Option<oneshot::Sender<Result<(), (axum::http::StatusCode, Value)>>>,
    pub frames: &'a mpsc::Sender<Bytes>,
    pub admitted: std::time::Instant,
}
#[derive(Clone)]
pub struct Upstream {
    client: Client,
}
impl Upstream {
    pub fn new() -> Result<Self, String> {
        let client = Client::builder()
            .redirect(Policy::none())
            .retry(reqwest::retry::never())
            .no_proxy()
            .timeout(Duration::from_secs(120))
            .no_gzip()
            .no_brotli()
            .no_deflate()
            .no_zstd()
            .build()
            .map_err(|_| "upstream client configuration failed")?;
        Ok(Self { client })
    }
    pub fn validate_prepared(
        value: &Value,
        request: &ChatRequest,
        worker: &WorkerEndpoint,
    ) -> Result<Prepared, String> {
        if value.get("status").and_then(Value::as_str) != Some("prepared") {
            return Err("preparation response invalid".into());
        }
        let record = value
            .get("prepared")
            .and_then(Value::as_object)
            .ok_or("preparation record invalid")?;
        if record.keys().any(|k| {
            ![
                "prompt_tokens",
                "prompt_token_ids",
                "formatted_prompt_sha256",
                "chat_template_sha256",
                "eos_token_ids",
            ]
            .contains(&k.as_str())
        }) || record.len() != 5
        {
            return Err("preparation record invalid".into());
        }
        let count = record
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .filter(|n| *n <= 2048)
            .ok_or("preparation token count invalid")?;
        let prompt_ids = parse_ids(record.get("prompt_token_ids"), true)?;
        let eos_ids = parse_ids(record.get("eos_token_ids"), false)?;
        if prompt_ids.len() as u64 != count
            || eos_ids.is_empty()
            || eos_ids.windows(2).any(|w| w[0] >= w[1])
            || count + request.max_tokens as u64 > 2048
        {
            return Err("preparation token contract invalid".into());
        }
        for field in ["formatted_prompt_sha256", "chat_template_sha256"] {
            let hash = record
                .get(field)
                .and_then(Value::as_str)
                .ok_or("preparation hash invalid")?;
            if hash.len() != 64
                || !hash
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err("preparation hash invalid".into());
            }
        }
        let endpoint = value
            .get("endpoint")
            .and_then(Value::as_str)
            .ok_or("preparation endpoint invalid")?;
        if endpoint != worker.origin {
            return Err("preparation endpoint does not match configured worker".into());
        }
        Ok(Prepared {
            prompt_tokens: count,
            prompt_ids,
            eos_ids,
            endpoint: endpoint.into(),
        })
    }
    pub async fn forward(
        &self,
        worker: &WorkerEndpoint,
        prepared: &Prepared,
        request: &ChatRequest,
        id: &str,
    ) -> Result<Verified, String> {
        let url = format!("{}/v1/chat/completions", prepared.endpoint);
        let payload = worker_payload(request, prepared, false);
        let mut auth = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", worker.token))
            .map_err(|_| "worker credential invalid")?;
        auth.set_sensitive(true);
        let response = self
            .client
            .post(url)
            .header(AUTHORIZATION, auth)
            .header(CONTENT_TYPE, "application/json")
            .header("x-request-id", id)
            .json(&payload)
            .send()
            .await
            .map_err(|_| "upstream transport failed")?;
        let status = response.status();
        if !status.is_success() {
            return Err("upstream status was not successful".into());
        }
        let mut body = Vec::new();
        let mut stream = response.bytes_stream();
        use futures_util::StreamExt;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| "upstream body was incomplete")?;
            if body.len().saturating_add(chunk.len()) > MAX_RESPONSE {
                return Err("upstream response exceeded the limit".into());
            }
            body.extend_from_slice(&chunk);
        }
        let value = rust_control_plane::control_protocol::parse_strict_json(&body)
            .map_err(|_| "upstream JSON is invalid")?;
        verify_completion(&value, request, id, prepared)?;
        let prompt_tokens = value
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .ok_or("upstream usage invalid")?;
        let completion_tokens = value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .ok_or("upstream usage invalid")?;
        let mut choice = json!({"index":0,"message":{"role":"assistant","content":value["choices"][0]["message"]["content"]},"finish_reason":value["choices"][0]["finish_reason"]});
        if let Some(ids) = value.pointer("/choices/0/token_ids") {
            let rows = ids.as_array().ok_or("upstream token IDs invalid")?;
            if rows
                .iter()
                .any(|id| id.as_u64().is_none_or(|id| id > u32::MAX as u64))
            {
                return Err("upstream token IDs invalid".into());
            }
            choice["token_ids"] = ids.clone();
        }
        let created = value
            .get("created")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
            });
        let public = json!({"id":value["id"],"object":"chat.completion","created":created,"model":request.model,"choices":[choice],"usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens}});
        Ok(Verified {
            response: public,
            body_bytes: body.len(),
            status: status.as_u16(),
            prompt_tokens,
            completion_tokens,
        })
    }

    pub async fn open_stream(
        &self,
        worker: &WorkerEndpoint,
        prepared: &Prepared,
        request: &ChatRequest,
        id: &str,
    ) -> Result<reqwest::Response, String> {
        let url = format!("{}/v1/chat/completions", prepared.endpoint);
        let payload = worker_payload(request, prepared, true);
        let mut auth = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", worker.token))
            .map_err(|_| "worker credential invalid")?;
        auth.set_sensitive(true);
        let response = self
            .client
            .post(url)
            .header(AUTHORIZATION, auth)
            .header(CONTENT_TYPE, "application/json")
            .header("x-request-id", id)
            .json(&payload)
            .send()
            .await
            .map_err(|_| "upstream transport failed")?;
        if !response.status().is_success() {
            return Err("upstream status was not successful".into());
        }
        if response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .is_none_or(|v| !v.trim().eq_ignore_ascii_case("text/event-stream"))
        {
            return Err("upstream content type invalid".into());
        }
        Ok(response)
    }

    pub async fn consume_stream(
        &self,
        worker: &WorkerEndpoint,
        prepared: &Prepared,
        request: &ChatRequest,
        id: &str,
        delivery: StreamDelivery<'_>,
    ) -> Result<StreamVerified, StreamFailure> {
        use axum::http::StatusCode;
        let start = &mut *delivery.start;
        let frames = delivery.frames;
        let admitted = delivery.admitted;
        let response = match self.open_stream(worker, prepared, request, id).await {
            Ok(response) => response,
            Err(_) => {
                if let Some(tx) = start.take() {
                    let _=tx.send(Err((StatusCode::BAD_GATEWAY,json!({"error":{"code":"upstream_failed","message":"The inference worker failed to provide a valid response.","request_id":id}}))));
                }
                return Err(StreamFailure { started: false });
            }
        };
        let status = response.status().as_u16();
        let mut body = response.bytes_stream();
        let mut parser = crate::sse::SseParser::new();
        let mut validator = crate::sse::StreamValidator::new(request, prepared, id);
        let mut started = false;
        let mut delivery = true;
        let mut first_content_ms = None;
        let mut client_disconnected = false;
        let mut slow_consumer = false;
        while let Some(chunk) = body.next().await {
            let chunk = match chunk {
                Ok(v) => v,
                Err(_) => {
                    return self
                        .stream_failure(id, started, delivery, frames, start)
                        .await
                }
            };
            let events = match parser.feed(&chunk) {
                Ok(v) => v,
                Err(_) => {
                    return self
                        .stream_failure(id, started, delivery, frames, start)
                        .await
                }
            };
            for event in events {
                let result = match validator.accept(event) {
                    Ok(v) => v,
                    Err(_) => {
                        return self
                            .stream_failure(id, started, delivery, frames, start)
                            .await
                    }
                };
                if let Some(validated) = result {
                    if !started {
                        if let Some(tx) = start.take() {
                            let _ = tx.send(Ok(()));
                        }
                        started = true;
                    }
                    if validated.content_nonempty && first_content_ms.is_none() {
                        first_content_ms = Some(admitted.elapsed().as_millis() as u64);
                    }
                    if validated.usage_only || (validated.terminal && !validated.content_nonempty) {
                        continue;
                    }
                    if delivery {
                        let encoded = serde_json::to_vec(&validated.public)
                            .map_err(|_| StreamFailure { started })?;
                        if encoded.len() + b"data: \n\n".len() > MAX_PUBLIC_SSE_FRAME_BYTES {
                            return self
                                .stream_failure(id, started, delivery, frames, start)
                                .await;
                        }
                        let frame = Bytes::from(
                            [b"data: ".as_slice(), encoded.as_slice(), b"\n\n"].concat(),
                        );
                        match tokio::time::timeout(PUBLIC_QUEUE_STALL, frames.send(frame)).await {
                            Ok(Ok(())) => {}
                            Ok(Err(_)) => {
                                delivery = false;
                                client_disconnected = true;
                            }
                            Err(_) => {
                                delivery = false;
                                slow_consumer = true;
                            }
                        }
                    }
                }
            }
        }
        let trailing_events = match parser.finish() {
            Ok(events) => events,
            Err(_) => {
                return self
                    .stream_failure(id, started, delivery, frames, start)
                    .await;
            }
        };
        for event in trailing_events {
            let validated = match validator.accept(event) {
                Ok(value) => value,
                Err(_) => {
                    return self
                        .stream_failure(id, started, delivery, frames, start)
                        .await;
                }
            };
            if let Some(validated) = validated {
                if !started {
                    if let Some(tx) = start.take() {
                        let _ = tx.send(Ok(()));
                    }
                    started = true;
                }
                if validated.content_nonempty && first_content_ms.is_none() {
                    first_content_ms = Some(admitted.elapsed().as_millis() as u64);
                }
                if (validated.content_nonempty || !validated.terminal)
                    && !validated.usage_only
                    && delivery
                {
                    let encoded = serde_json::to_vec(&validated.public)
                        .map_err(|_| StreamFailure { started })?;
                    if encoded.len() + b"data: \n\n".len() > MAX_PUBLIC_SSE_FRAME_BYTES {
                        return self
                            .stream_failure(id, started, delivery, frames, start)
                            .await;
                    }
                    let frame =
                        Bytes::from([b"data: ".as_slice(), encoded.as_slice(), b"\n\n"].concat());
                    match tokio::time::timeout(PUBLIC_QUEUE_STALL, frames.send(frame)).await {
                        Ok(Ok(())) => {}
                        Ok(Err(_)) => {
                            delivery = false;
                            client_disconnected = true;
                        }
                        Err(_) => {
                            delivery = false;
                            slow_consumer = true;
                        }
                    }
                }
            }
        }
        if validator.terminal().is_err() {
            return self
                .stream_failure(id, started, delivery, frames, start)
                .await;
        }
        let (_, usage) = validator
            .terminal()
            .map_err(|_| StreamFailure { started })?;
        let terminal_frames = validator
            .terminal_frames(id, &request.model)
            .map_err(|_| StreamFailure { started })?;
        Ok(StreamVerified {
            body_bytes: parser.body_bytes(),
            status,
            prompt_tokens: usage["prompt_tokens"].as_u64().unwrap_or(0),
            completion_tokens: usage["completion_tokens"].as_u64().unwrap_or(0),
            terminal_frames,
            first_content_ms,
            client_disconnected,
            slow_consumer,
        })
    }

    async fn stream_failure<T>(
        &self,
        id: &str,
        started: bool,
        delivery: bool,
        frames: &mpsc::Sender<Bytes>,
        start: &mut Option<oneshot::Sender<Result<(), (axum::http::StatusCode, Value)>>>,
    ) -> Result<T, StreamFailure> {
        if started {
            if delivery {
                let error = format!(
                    "data: {}\n\n",
                    json!({"error":{"code":"upstream_failed","message":"The inference worker failed to provide a valid response.","request_id":id}})
                );
                let _ =
                    tokio::time::timeout(PUBLIC_QUEUE_STALL, frames.send(Bytes::from(error))).await;
            }
        } else if let Some(tx) = start.take() {
            let _=tx.send(Err((axum::http::StatusCode::BAD_GATEWAY,json!({"error":{"code":"upstream_failed","message":"The inference worker failed to provide a valid response.","request_id":id}}))));
        }
        Err(StreamFailure { started })
    }
}

fn worker_payload(request: &ChatRequest, prepared: &Prepared, stream: bool) -> Value {
    let mut payload = json!({
        "model": request.model,
        "messages": request.messages.iter().map(|m| json!({"role":m.role,"content":m.content})).collect::<Vec<_>>(),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.max_tokens,
        "n": 1,
        "seed": 0,
        "top_k": -1,
        "min_p": 0,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "repetition_penalty": 1,
        "ignore_eos": false,
        "min_tokens": request.min_tokens,
        "stop_token_ids": prepared.eos_ids,
        "skip_special_tokens": true,
        "return_token_ids": true,
        "chat_template_kwargs": {"enable_thinking": false},
        "stream": stream
    });
    if stream {
        payload["stream_options"] = json!({"include_usage": true});
    }
    payload
}

fn parse_ids(value: Option<&Value>, allow_empty: bool) -> Result<Vec<u64>, String> {
    let rows = value
        .and_then(Value::as_array)
        .ok_or("preparation token IDs invalid")?;
    if !allow_empty && rows.is_empty() {
        return Err("preparation token IDs invalid".into());
    }
    rows.iter()
        .map(|v| {
            v.as_u64()
                .filter(|n| *n <= u32::MAX as u64)
                .ok_or_else(|| "preparation token IDs invalid".into())
        })
        .collect()
}
fn verify_completion(
    value: &Value,
    request: &ChatRequest,
    id: &str,
    prep: &Prepared,
) -> Result<(), String> {
    if !value.is_object()
        || value.get("error").is_some()
        || value.get("object").and_then(Value::as_str) != Some("chat.completion")
        || value.get("model").and_then(Value::as_str) != Some(request.model.as_str())
        || value.get("id").and_then(Value::as_str) != Some(format!("chatcmpl-{id}").as_str())
        || value
            .get("choices")
            .and_then(Value::as_array)
            .is_none_or(|v| v.len() != 1)
        || value.pointer("/choices/0/index").and_then(Value::as_u64) != Some(0)
        || value
            .pointer("/choices/0/message/role")
            .and_then(Value::as_str)
            != Some("assistant")
        || value
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .is_none()
        || !matches!(
            value
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str),
            Some("stop" | "length")
        )
    {
        return Err("upstream completion contract invalid".into());
    }
    for f in ["reasoning", "reasoning_content", "tool_calls"] {
        if value
            .pointer(&format!("/choices/0/message/{f}"))
            .is_some_and(|v| !v.is_null() && *v != "" && *v != json!([]))
        {
            return Err("upstream completion contract invalid".into());
        }
    }
    let usage = value
        .get("usage")
        .and_then(Value::as_object)
        .ok_or("upstream usage invalid")?;
    let prompt = usage
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .ok_or("upstream usage invalid")?;
    let completion = usage
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .filter(|n| (request.min_tokens as u64..=request.max_tokens as u64).contains(n))
        .ok_or("upstream usage invalid")?;
    let total = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .ok_or("upstream usage invalid")?;
    if prompt != prep.prompt_tokens
        || total != prompt + completion
        || (request.min_tokens > 0
            && value
                .pointer("/choices/0/token_ids")
                .and_then(Value::as_array)
                .is_none_or(|ids| {
                    ids.len() as u64 != completion
                        || ids
                            .iter()
                            .any(|id| id.as_u64().is_none_or(|id| id > u32::MAX as u64))
                }))
        || (value
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            == Some("length")
            && completion != request.max_tokens as u64)
    {
        return Err("upstream completion usage invalid".into());
    }
    let ids = value
        .get("prompt_token_ids")
        .and_then(Value::as_array)
        .ok_or("upstream prompt token IDs missing")?;
    if ids
        .iter()
        .map(Value::as_u64)
        .collect::<Option<Vec<_>>>()
        .as_deref()
        != Some(prep.prompt_ids.as_slice())
    {
        return Err("upstream prompt token IDs differ from preparation".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_respects_minimum() {
        let request = crate::api::parse_request(br#"{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"min_tokens":2}"#).unwrap().0;
        let prepared = Prepared {
            prompt_tokens: 1,
            prompt_ids: vec![1],
            eos_ids: vec![2],
            endpoint: "http://127.0.0.1:1".into(),
        };
        let mut response = json!({"id":"chatcmpl-abc","object":"chat.completion","model":"m",
            "choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop","token_ids":[13]}],
            "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},"prompt_token_ids":[1]});
        assert!(verify_completion(&response, &request, "abc", &prepared).is_err());
        response["usage"]["completion_tokens"] = json!(2);
        response["usage"]["total_tokens"] = json!(3);
        assert!(verify_completion(&response, &request, "abc", &prepared).is_err());
        response["choices"][0]["token_ids"] = json!([13, 13]);
        assert!(verify_completion(&response, &request, "abc", &prepared).is_ok());
    }
}
