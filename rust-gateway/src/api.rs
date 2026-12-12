use axum::{
    body::{to_bytes, Body},
    extract::State,
    http::{header, HeaderMap, Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use bytes::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc, oneshot};

pub const MAX_BODY: usize = 65_536;
pub const MAX_HANDLERS: usize = 256;
pub const MAX_PUBLIC_FRAMES: usize = 8;
pub const BODY_TIMEOUT: Duration = Duration::from_secs(10);
pub const RESPONSE_WRITE_BUDGET: Duration = Duration::from_secs(5);

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub min_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
}
#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub fn parse_request(bytes: &[u8]) -> Result<(ChatRequest, bool), ()> {
    let value = rust_control_plane::control_protocol::parse_strict_json(bytes).map_err(|_| ())?;
    let object = value.as_object().ok_or(())?;
    let allowed = [
        "model",
        "messages",
        "max_tokens",
        "min_tokens",
        "temperature",
        "top_p",
        "stream",
    ];
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(());
    }
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or(())?
        .to_owned();
    let rows = object
        .get("messages")
        .and_then(Value::as_array)
        .filter(|v| (1..=64).contains(&v.len()))
        .ok_or(())?;
    let mut messages = Vec::with_capacity(rows.len());
    let mut chars = 0usize;
    for row in rows {
        let map = row.as_object().ok_or(())?;
        if map
            .keys()
            .any(|k| !["role", "content"].contains(&k.as_str()))
        {
            return Err(());
        }
        let role = map
            .get("role")
            .and_then(Value::as_str)
            .filter(|r| ["system", "user", "assistant"].contains(r))
            .ok_or(())?
            .to_owned();
        let content = map
            .get("content")
            .and_then(Value::as_str)
            .ok_or(())?
            .to_owned();
        if content.chars().all(py_whitespace) {
            return Err(());
        }
        chars = chars.checked_add(content.chars().count()).ok_or(())?;
        messages.push(ChatMessage { role, content });
    }
    if chars > 16_384 {
        return Err(());
    }
    let max_tokens = match object.get("max_tokens") {
        None => 100,
        Some(v) => u32::try_from(v.as_u64().ok_or(())?).map_err(|_| ())?,
    };
    if !(1..=512).contains(&max_tokens) {
        return Err(());
    }
    let min_tokens = match object.get("min_tokens") {
        None => 0,
        Some(v) => u32::try_from(v.as_u64().ok_or(())?).map_err(|_| ())?,
    };
    if min_tokens > max_tokens {
        return Err(());
    }
    let temperature = match object.get("temperature") {
        None => 0.0,
        Some(v) => numeric(v).ok_or(())?,
    };
    let top_p = match object.get("top_p") {
        None => 1.0,
        Some(v) => numeric(v).ok_or(())?,
    };
    if !temperature.is_finite()
        || !(0.0..=2.0).contains(&temperature)
        || !top_p.is_finite()
        || top_p <= 0.0
        || top_p > 1.0
        || (temperature == 0.0 && top_p != 1.0)
    {
        return Err(());
    }
    let stream = match object.get("stream") {
        None => false,
        Some(v) => v.as_bool().ok_or(())?,
    };
    Ok((
        ChatRequest {
            model,
            messages,
            max_tokens,
            min_tokens,
            temperature,
            top_p,
        },
        stream,
    ))
}
fn numeric(v: &Value) -> Option<f64> {
    if v.is_boolean() {
        None
    } else {
        v.as_f64()
    }
}
fn py_whitespace(c: char) -> bool {
    c.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&c)
}

pub fn app_error(status: StatusCode, code: &'static str, msg: &'static str, id: &str) -> Response {
    let mut response = (
        status,
        [("x-request-id", id)],
        Json(json!({"error":{"code":code,"message":msg,"request_id":id}})),
    )
        .into_response();
    if status == StatusCode::UNAUTHORIZED {
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            header::HeaderValue::from_static("Bearer"),
        );
    }
    response
}
pub fn authorized(headers: &HeaderMap, token: Option<&str>) -> bool {
    let Some(token) = token else { return true };
    let values: Vec<_> = headers.get_all(header::AUTHORIZATION).iter().collect();
    if values.len() != 1 {
        return false;
    }
    let Ok(value) = values[0].to_str() else {
        return false;
    };
    let Some(candidate) = value.strip_prefix("Bearer ") else {
        return false;
    };
    token.as_bytes().ct_eq(candidate.as_bytes()).into()
}

pub async fn health() -> Json<Value> {
    Json(json!({"status":"alive"}))
}

pub async fn record_status(
    State(app): State<crate::App>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let response = next.run(request).await;
    let status = response.status();
    app.metrics.record_http_status(status.as_u16());
    if !status.is_success() {
        app.metrics.errors.fetch_add(1, Ordering::Relaxed);
    }
    response
}

pub async fn ready(State(app): State<crate::App>) -> Response {
    let ok = app.admission.ready(
        app.config
            .raw
            .models
            .values()
            .map(|m| rust_control_plane::identity::ModelId(m.id.clone())),
    ) && app.control.healthy()
        && !app.shutting_down.load(std::sync::atomic::Ordering::Acquire);
    (
        if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({"status":if ok {"ready"} else {"not_ready"}})),
    )
        .into_response()
}

pub async fn metrics(State(app): State<crate::App>, headers: HeaderMap) -> Response {
    let id = crate::requests::request_id();
    if !authorized(&headers, app.config.api_token.as_deref()) {
        return app_error(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "A valid bearer token is required.",
            &id,
        );
    }
    Json(app.metrics.snapshot(&app).await).into_response()
}

pub async fn completion(State(app): State<crate::App>, request: Request<Body>) -> Response {
    let cancellation = Arc::new(AtomicBool::new(false));
    let id = crate::requests::request_id();
    if !authorized(request.headers(), app.config.api_token.as_deref()) {
        return app_error(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "A valid bearer token is required.",
            &id,
        );
    }
    if request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
        .is_some_and(|n| n > MAX_BODY)
    {
        return app_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
            "Request body is too large.",
            &id,
        );
    }
    let permit = match app.handlers.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return app_error(
                StatusCode::TOO_MANY_REQUESTS,
                "server_busy",
                "The inference request queue is full.",
                &id,
            )
        }
    };
    let (_parts, body) = request.into_parts();
    let read = tokio::time::timeout(BODY_TIMEOUT, to_bytes(body, MAX_BODY)).await;
    let bytes = match read {
        Err(_) => {
            return app_error(
                StatusCode::REQUEST_TIMEOUT,
                "request_body_timeout",
                "Request body deadline expired.",
                &id,
            )
        }
        Ok(Err(_)) => {
            return app_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                "Request body is too large.",
                &id,
            )
        }
        Ok(Ok(b)) => b,
    };
    let (chat, stream) = match parse_request(&bytes) {
        Ok(value) => value,
        Err(_) => {
            return app_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_request",
                "Request does not match the supported schema.",
                &id,
            )
        }
    };
    if !app
        .config
        .raw
        .models
        .values()
        .any(|model| model.id == chat.model)
    {
        return app_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_request",
            "Request does not match the supported schema.",
            &id,
        );
    }
    if stream {
        let permit = Arc::new(permit);
        let client_guard = ClientCancellation(cancellation.clone());
        let (start_tx, start_rx) = oneshot::channel();
        let (frames_tx, frames_rx) = mpsc::channel(MAX_PUBLIC_FRAMES);
        let task_app = app.clone();
        let task_id = id.clone();
        let task_cancel = cancellation.clone();
        let task_permit = permit.clone();
        tokio::spawn(async move {
            let _permit = task_permit;
            let result = task_app
                .execute(chat, task_id, task_cancel, Some(start_tx), Some(frames_tx))
                .await;
            if result.0 != StatusCode::OK {
                task_app.metrics.errors.fetch_add(1, Ordering::Relaxed);
            }
        });
        match start_rx.await {
            Ok(Ok(())) => {
                app.metrics.streams_started.fetch_add(1, Ordering::Relaxed);
            }
            Ok(Err((status, value))) => {
                return (status, [("x-request-id", id)], Json(value)).into_response()
            }
            Err(_) => {
                return app_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "not_ready",
                    "Inference is unavailable.",
                    &id,
                )
            }
        }
        let stream_metrics = app.metrics.clone();
        let body_stream = stream::unfold(
            (
                frames_rx,
                Some(StreamingBodyOwnership {
                    _client_guard: client_guard,
                    _permit: permit,
                }),
                stream_metrics,
            ),
            |(mut rx, guard, metrics)| async move {
                match rx.recv().await {
                    Some(frame) => {
                        if frame
                            .windows(b"data: [DONE]\n\n".len())
                            .any(|window| window == b"data: [DONE]\n\n")
                        {
                            metrics
                                .stream_bodies_terminal_produced
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Some((
                            Ok::<Bytes, std::convert::Infallible>(frame),
                            (rx, guard, metrics),
                        ))
                    }
                    None => {
                        drop(guard);
                        None
                    }
                }
            },
        );
        let mut response = Response::new(Body::from_stream(body_stream));
        *response.status_mut() = StatusCode::OK;
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            "text/event-stream; charset=utf-8".parse().unwrap(),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        response
            .headers_mut()
            .insert("x-request-id", id.parse().unwrap());
        return response;
    }
    let _guard = ClientCancellation(cancellation.clone());
    let (tx, rx) = oneshot::channel();
    let task_app = app.clone();
    let task_id = id.clone();
    let task_cancellation = cancellation;
    tokio::spawn(async move {
        let _permit = permit;
        let response = task_app
            .execute(chat, task_id, task_cancellation, None, None)
            .await;
        let _ = tx.send(response);
    });
    match rx.await {
        Ok((status, value)) => (status, [("x-request-id", id)], Json(value)).into_response(),
        Err(_) => app_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            "Inference is unavailable.",
            &id,
        ),
    }
}

struct ClientCancellation(Arc<AtomicBool>);
impl Drop for ClientCancellation {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct StreamingBodyOwnership {
    _client_guard: ClientCancellation,
    _permit: Arc<tokio::sync::OwnedSemaphorePermit>,
}

#[cfg(test)]
mod tests {
    use super::*;
    const MODEL: &str = "Qwen/Qwen2.5-0.5B-Instruct";
    fn body(extra: &str) -> Vec<u8> {
        format!(r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"hello"}}]{extra}}}"#)
            .into_bytes()
    }
    #[test]
    fn defaults_and_stream_are_parsed() {
        let (v, s) = parse_request(&body("")).unwrap();
        assert!(!s);
        assert_eq!(v.max_tokens, 100);
        assert_eq!(v.min_tokens, 0);
        assert_eq!(v.temperature, 0.0);
        assert_eq!(v.top_p, 1.0);
        assert!(parse_request(&body(",\"stream\":true")).unwrap().1);
    }
    #[test]
    fn strict_schema_rejects_unknown_duplicate_and_wrong_types() {
        assert!(parse_request(&body(",\"extra\":1")).is_err());
        assert!(parse_request(br#"{"model":"x","model":"y","messages":[]}"#).is_err());
        assert!(parse_request(&body(",\"temperature\":true")).is_err());
        assert!(parse_request(br#"{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"x","extra":1}]}"#).is_err());
    }
    #[test]
    fn numeric_and_unicode_bounds_are_enforced() {
        assert!(parse_request(&body(",\"max_tokens\":0")).is_err());
        assert!(parse_request(&body(",\"max_tokens\":8,\"min_tokens\":9")).is_err());
        assert_eq!(
            parse_request(&body(",\"max_tokens\":64,\"min_tokens\":64"))
                .unwrap()
                .0
                .min_tokens,
            64
        );
        assert!(parse_request(&body(",\"temperature\":0,\"top_p\":0.9")).is_err());
        assert!(parse_request(
            &format!(
                r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"{}"}}]}}"#,
                "a".repeat(16_385)
            )
            .into_bytes()
        )
        .is_err());
        assert!(parse_request(br#"{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"\u001c"}]}"#).is_err());
    }
}
