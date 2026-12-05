use crate::{api::ChatRequest, config::WorkerEndpoint};
use reqwest::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    redirect::Policy,
    Client,
};
use serde_json::{json, Value};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const MAX_RESPONSE: usize = 1_048_576;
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
        let payload = json!({"model":request.model,"messages":request.messages.iter().map(|m|json!({"role":m.role,"content":m.content})).collect::<Vec<_>>(),"temperature":request.temperature,"top_p":request.top_p,"max_tokens":request.max_tokens,"n":1,"seed":0,"top_k":-1,"min_p":0,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1,"ignore_eos":false,"min_tokens":0,"stop_token_ids":prepared.eos_ids,"skip_special_tokens":true,"return_token_ids":true,"chat_template_kwargs":{"enable_thinking":false},"stream":false});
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
        .filter(|n| *n <= request.max_tokens as u64)
        .ok_or("upstream usage invalid")?;
    let total = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .ok_or("upstream usage invalid")?;
    if prompt != prep.prompt_tokens
        || total != prompt + completion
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
