use crate::{api::ChatRequest, upstream::Prepared};
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_EVENT_BYTES: usize = 65_536;
pub const MAX_RESPONSE_BYTES: usize = 1_048_576;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub name: Option<String>,
    pub data: String,
}

#[derive(Default)]
pub struct SseParser {
    line: Vec<u8>,
    data: Vec<String>,
    name: Option<String>,
    event_bytes: usize,
    pending_cr: bool,
    first_line: bool,
    done: bool,
    body_bytes: usize,
}

impl SseParser {
    pub fn new() -> Self {
        Self {
            first_line: true,
            ..Self::default()
        }
    }

    pub fn body_bytes(&self) -> usize {
        self.body_bytes
    }

    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, String> {
        self.body_bytes = self
            .body_bytes
            .checked_add(bytes.len())
            .ok_or("body limit")?;
        if self.body_bytes > MAX_RESPONSE_BYTES {
            return Err("body limit".into());
        }
        let mut events = Vec::new();
        for &byte in bytes {
            if self.done {
                if byte == b'\r' || byte == b'\n' {
                    continue;
                }
                return Err("data after done".into());
            }
            if self.pending_cr {
                self.pending_cr = false;
                self.end_line(&mut events)?;
                if byte == b'\n' {
                    continue;
                }
            }
            self.event_bytes += 1;
            if self.event_bytes > MAX_EVENT_BYTES {
                return Err("event limit".into());
            }
            match byte {
                b'\r' => self.pending_cr = true,
                b'\n' => self.end_line(&mut events)?,
                _ => self.line.push(byte),
            }
        }
        Ok(events)
    }

    pub fn finish(&mut self) -> Result<Vec<SseEvent>, String> {
        let mut events = Vec::new();
        if self.pending_cr {
            self.pending_cr = false;
            self.end_line(&mut events)?;
        }
        if !self.line.is_empty() || !self.data.is_empty() || self.name.is_some() {
            return Err("truncated event".into());
        }
        Ok(events)
    }

    fn end_line(&mut self, events: &mut Vec<SseEvent>) -> Result<(), String> {
        if self.line.is_empty() {
            if !self.data.is_empty() || self.name.is_some() {
                let event = SseEvent {
                    name: self.name.take(),
                    data: std::mem::take(&mut self.data).join("\n"),
                };
                if event.data == "[DONE]" {
                    self.done = true;
                }
                events.push(event);
            }
            self.event_bytes = 0;
            return Ok(());
        }
        if self.first_line {
            self.first_line = false;
            if self.line.starts_with(&[0xEF, 0xBB, 0xBF]) {
                self.line.drain(..3);
            }
        }
        let line = std::str::from_utf8(&self.line).map_err(|_| "invalid UTF-8")?;
        if !line.starts_with(':') {
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "data" => self.data.push(value.to_owned()),
                "event" => self.name = Some(value.to_owned()),
                "id" | "retry" | "" => {}
                _ => {}
            }
        }
        self.line.clear();
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ValidatedChunk {
    pub public: Value,
    pub content_nonempty: bool,
    pub terminal: bool,
    pub usage_only: bool,
}

pub struct StreamValidator<'a> {
    request: &'a ChatRequest,
    prepared: &'a Prepared,
    id: &'a str,
    created: Option<u64>,
    finish: Option<String>,
    terminal_token_ids: Option<Value>,
    output_ids: u64,
    usage: Option<Value>,
    first: bool,
    done: bool,
}

impl<'a> StreamValidator<'a> {
    pub fn new(request: &'a ChatRequest, prepared: &'a Prepared, id: &'a str) -> Self {
        Self {
            request,
            prepared,
            id,
            created: None,
            finish: None,
            terminal_token_ids: None,
            output_ids: 0,
            usage: None,
            first: true,
            done: false,
        }
    }

    pub fn accept(&mut self, event: SseEvent) -> Result<Option<ValidatedChunk>, String> {
        if self.done {
            return Err("event after done".into());
        }
        if event
            .name
            .as_deref()
            .is_some_and(|n| !n.is_empty() && n != "message")
        {
            return Err("invalid event name".into());
        }
        if event.data == "[DONE]" {
            if self.finish.is_none() || self.usage.is_none() {
                return Err("incomplete stream".into());
            }
            self.done = true;
            return Ok(None);
        }
        if event.data.is_empty() {
            return Ok(None);
        }
        let value = rust_control_plane::control_protocol::parse_strict_json(event.data.as_bytes())
            .map_err(|_| "invalid JSON")?;
        if !value.is_object()
            || value.get("error").is_some()
            || value.get("object").and_then(Value::as_str) != Some("chat.completion.chunk")
            || value.get("model").and_then(Value::as_str) != Some(self.request.model.as_str())
            || value.get("id").and_then(Value::as_str)
                != Some(format!("chatcmpl-{}", self.id).as_str())
        {
            return Err("invalid chunk identity".into());
        }
        if let Some(ids) = value.get("prompt_token_ids") {
            let ids = ids.as_array().ok_or("invalid prompt token IDs")?;
            let parsed = ids
                .iter()
                .map(Value::as_u64)
                .collect::<Option<Vec<_>>>()
                .ok_or("invalid prompt token IDs")?;
            if parsed != self.prepared.prompt_ids {
                return Err("prompt token IDs differ".into());
            }
        } else if self.first {
            return Err("missing prompt token IDs".into());
        }
        let created = match value.get("created") {
            Some(v) => Some(v.as_u64().ok_or("invalid created")?),
            None => None,
        };
        if self.created.is_none() {
            self.created = Some(created.unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
            }));
        } else if created.is_some_and(|v| Some(v) != self.created) {
            return Err("created changed".into());
        }
        let choices = value
            .get("choices")
            .and_then(Value::as_array)
            .ok_or("invalid choices")?;
        let mut public_choices = Vec::new();
        let mut text = String::new();
        if choices.is_empty() {
            if self.finish.is_none() || value.get("usage").is_none_or(Value::is_null) {
                return Err("usage before finish".into());
            }
        } else {
            if self.finish.is_some() || choices.len() != 1 {
                return Err("invalid choice count".into());
            }
            let choice = &choices[0];
            if choice.get("index").and_then(Value::as_u64) != Some(0) {
                return Err("invalid choice index".into());
            }
            let delta = choice
                .get("delta")
                .and_then(Value::as_object)
                .ok_or("invalid delta")?;
            if delta
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|v| v != "assistant")
            {
                return Err("invalid role".into());
            }
            for key in ["reasoning", "reasoning_content", "tool_calls"] {
                if delta
                    .get(key)
                    .is_some_and(|v| !v.is_null() && *v != "" && *v != json!([]))
                {
                    return Err("unsupported delta content".into());
                }
            }
            match delta.get("content") {
                Some(Value::String(s)) => text = s.clone(),
                Some(Value::Null) | None => {}
                _ => return Err("invalid content".into()),
            }
            let finish = choice.get("finish_reason");
            if !finish.is_none_or(Value::is_null) {
                let f = finish
                    .and_then(Value::as_str)
                    .filter(|v| ["stop", "length"].contains(v))
                    .ok_or("invalid finish")?;
                self.finish = Some(f.to_owned());
            }
            let mut clean_delta = serde_json::Map::new();
            if self.first {
                clean_delta.insert("role".into(), json!("assistant"));
            }
            if !text.is_empty() {
                clean_delta.insert("content".into(), json!(text));
            }
            let mut public_choice = json!({"index":0,"delta":clean_delta,"finish_reason":null});
            if let Some(ids) = choice.get("token_ids") {
                if !ids.as_array().is_some_and(|a| {
                    a.iter()
                        .all(|v| v.as_u64().is_some_and(|n| n <= u32::MAX as u64))
                }) {
                    return Err("invalid token IDs".into());
                }
                public_choice["token_ids"] = ids.clone();
                if self.request.min_tokens > 0 {
                    self.output_ids = self
                        .output_ids
                        .checked_add(ids.as_array().unwrap().len() as u64)
                        .filter(|n| *n <= self.request.max_tokens as u64)
                        .ok_or("invalid token IDs")?;
                }
                if self.finish.is_some() && text.is_empty() {
                    self.terminal_token_ids = Some(ids.clone());
                }
            }
            public_choices.push(public_choice);
        }
        if let Some(usage) = value.get("usage").filter(|v| !v.is_null()) {
            if self.finish.is_none() || self.usage.is_some() {
                return Err("invalid usage order".into());
            }
            let prompt = usage
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .ok_or("invalid usage")?;
            let completion = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .filter(|v| {
                    (self.request.min_tokens as u64..=self.request.max_tokens as u64).contains(v)
                })
                .ok_or("invalid usage")?;
            let total = usage
                .get("total_tokens")
                .and_then(Value::as_u64)
                .ok_or("invalid usage")?;
            if prompt != self.prepared.prompt_tokens
                || total != prompt + completion
                || (self.request.min_tokens > 0 && self.output_ids != completion)
                || (self.finish.as_deref() == Some("length")
                    && completion != self.request.max_tokens as u64)
            {
                return Err("invalid usage".into());
            }
            self.usage = Some(
                json!({"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":total}),
            );
        }
        let mut public = json!({"id":format!("chatcmpl-{}",self.id),"object":"chat.completion.chunk","created":self.created,"model":self.request.model,"choices":public_choices});
        if self.first {
            public["prompt_token_ids"] = json!(self.prepared.prompt_ids);
        }
        if choices.is_empty() {
            public["usage"] = self.usage.clone().unwrap_or(Value::Null);
        }
        self.first = false;
        Ok(Some(ValidatedChunk {
            public,
            content_nonempty: !text.is_empty(),
            terminal: self.finish.is_some(),
            usage_only: choices.is_empty(),
        }))
    }

    pub fn terminal_frames(&self, id: &str, model: &str) -> Result<Vec<String>, String> {
        let (finish, usage) = self.terminal()?;
        let created = self.created.ok_or("missing created")?;
        let mut finish_chunk = json!({"id":format!("chatcmpl-{id}"),"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":0,"delta":{},"finish_reason":finish}]});
        if let Some(ids) = &self.terminal_token_ids {
            finish_chunk["choices"][0]["token_ids"] = ids.clone();
        }
        let usage_chunk = json!({"id":format!("chatcmpl-{id}"),"object":"chat.completion.chunk","created":created,"model":model,"choices":[],"usage":usage});
        Ok(vec![
            format!("data: {}\n\n", finish_chunk),
            format!("data: {}\n\n", usage_chunk),
            "data: [DONE]\n\n".into(),
        ])
    }

    pub fn terminal(&self) -> Result<(String, Value), String> {
        if !self.done {
            return Err("missing done".into());
        }
        let finish = self.finish.clone().ok_or("missing finish")?;
        let usage = self.usage.clone().ok_or("missing usage")?;
        Ok((finish, usage))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_handles_every_split_and_crlf_bom_multiline() {
        let input = b"\xef\xbb\xbf:ping\r\ndata: {\"x\":\r\ndata: 1}\r\n\r\ndata: [DONE]\r\n\r\n";
        for split in 0..=input.len() {
            let mut parser = SseParser::new();
            let mut events = parser.feed(&input[..split]).unwrap();
            events.extend(parser.feed(&input[split..]).unwrap());
            events.extend(parser.finish().unwrap());
            assert_eq!(
                events,
                vec![
                    SseEvent {
                        name: None,
                        data: "{\"x\":\n1}".into()
                    },
                    SseEvent {
                        name: None,
                        data: "[DONE]".into()
                    },
                ]
            );
        }
    }

    #[test]
    fn parser_accepts_utf8_split_and_rejects_bad_or_truncated_events() {
        let input = "data: héllo\n\n".as_bytes();
        for split in 0..=input.len() {
            let mut parser = SseParser::new();
            let mut events = parser.feed(&input[..split]).unwrap();
            events.extend(parser.feed(&input[split..]).unwrap());
            parser.finish().unwrap();
            assert_eq!(events[0].data, "héllo");
        }
        let mut parser = SseParser::new();
        assert!(parser.feed(b"data: \xff\n\n").is_err());
        let mut parser = SseParser::new();
        parser.feed(b"data: partial").unwrap();
        assert!(parser.finish().is_err());
    }

    #[test]
    fn parser_enforces_event_body_and_done_bounds() {
        let mut parser = SseParser::new();
        assert!(parser.feed(&vec![b'x'; MAX_EVENT_BYTES + 1]).is_err());
        let mut parser = SseParser::new();
        assert!(parser.feed(&vec![b'\n'; MAX_RESPONSE_BYTES + 1]).is_err());
        let mut parser = SseParser::new();
        parser.feed(b"data: [DONE]\n\n").unwrap();
        assert!(parser.feed(b":comment\n\n").is_err());
    }

    #[test]
    fn parser_accepts_cr_lines_comments_and_ignored_fields() {
        let input = b":heartbeat\rid: opaque\rretry: 100\revent: message\rdata: first\rdata: second\r\rdata: [DONE]\r\r";
        for split in 0..=input.len() {
            let mut parser = SseParser::new();
            let mut events = parser.feed(&input[..split]).unwrap();
            events.extend(parser.feed(&input[split..]).unwrap());
            events.extend(parser.finish().unwrap());
            assert_eq!(events.len(), 2);
            assert_eq!(events[0].name.as_deref(), Some("message"));
            assert_eq!(events[0].data, "first\nsecond");
            assert_eq!(events[1].data, "[DONE]");
        }
    }

    #[test]
    fn validator_requires_identity_prompt_usage_finish_and_done() {
        let request = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: 2,
            min_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
        };
        let prepared = Prepared {
            prompt_tokens: 1,
            prompt_ids: vec![11],
            eos_ids: vec![7],
            endpoint: "http://127.0.0.1:1".into(),
        };
        let mut validator = StreamValidator::new(&request, &prepared, "abc");
        let event = |s: String| SseEvent {
            name: None,
            data: s,
        };
        let first = json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null,"token_ids":[21]}]});
        let v = validator.accept(event(first.to_string())).unwrap().unwrap();
        assert!(v.content_nonempty);
        assert_eq!(v.public["choices"][0]["delta"]["content"], "hi");
        let finish = json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop","token_ids":[7]}]});
        let held = validator
            .accept(event(finish.to_string()))
            .unwrap()
            .unwrap();
        assert!(held.terminal);
        assert!(held.public["choices"][0]["finish_reason"].is_null());
        let usage = json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}});
        assert!(
            validator
                .accept(event(usage.to_string()))
                .unwrap()
                .unwrap()
                .usage_only
        );
        assert!(validator.accept(event("[DONE]".into())).unwrap().is_none());
        assert_eq!(validator.terminal().unwrap().0, "stop");
        let frames = validator.terminal_frames("abc", "m").unwrap();
        assert_eq!(frames.len(), 3);
        let finish: Value = serde_json::from_str(frames[0].trim_start_matches("data: ")).unwrap();
        assert_eq!(finish["choices"][0]["token_ids"], json!([7]));
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn validator_rejects_mismatch_and_missing_terminal_usage() {
        let request = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: 2,
            min_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
        };
        let prepared = Prepared {
            prompt_tokens: 1,
            prompt_ids: vec![11],
            eos_ids: vec![7],
            endpoint: "http://127.0.0.1:1".into(),
        };
        let mut validator = StreamValidator::new(&request, &prepared, "abc");
        assert!(validator
            .accept(SseEvent {
                name: None,
                data: json!({"id":"other","object":"chat.completion.chunk","model":"m"})
                    .to_string()
            })
            .is_err());
        let mut validator = StreamValidator::new(&request, &prepared, "abc");
        assert!(validator
            .accept(SseEvent {
                name: None,
                data: "[DONE]".into()
            })
            .is_err());
    }

    #[test]
    fn validator_accepts_zero_token_stop_and_length_at_limit() {
        let request = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: 2,
            min_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
        };
        let prepared = Prepared {
            prompt_tokens: 1,
            prompt_ids: vec![11],
            eos_ids: vec![7],
            endpoint: "http://127.0.0.1:1".into(),
        };
        let event = |value: Value| SseEvent {
            name: None,
            data: value.to_string(),
        };
        let mut stop = StreamValidator::new(&request, &prepared, "abc");
        stop.accept(event(json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}})))
            .unwrap();
        stop.accept(SseEvent {
            name: None,
            data: "[DONE]".into(),
        })
        .unwrap();
        assert_eq!(stop.terminal().unwrap().1["completion_tokens"], 0);

        let required = ChatRequest {
            min_tokens: 1,
            ..request.clone()
        };
        let mut short = StreamValidator::new(&required, &prepared, "abc");
        assert!(short.accept(event(json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}))).is_err());
        let mut forged = StreamValidator::new(&required, &prepared, "abc");
        assert!(forged.accept(event(json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop","token_ids":[21]}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}))).is_err());

        let mut length = StreamValidator::new(&request, &prepared, "abc");
        length.accept(event(json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}})))
            .unwrap();
        length
            .accept(SseEvent {
                name: None,
                data: "[DONE]".into(),
            })
            .unwrap();
        assert_eq!(length.terminal().unwrap().0, "length");
    }

    #[test]
    fn validator_rejects_duplicate_terminal_usage_and_hidden_content() {
        let request = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: 2,
            min_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
        };
        let prepared = Prepared {
            prompt_tokens: 1,
            prompt_ids: vec![11],
            eos_ids: vec![7],
            endpoint: "http://127.0.0.1:1".into(),
        };
        let mut validator = StreamValidator::new(&request, &prepared, "abc");
        let event = |name: Option<&str>, value: Value| SseEvent {
            name: name.map(str::to_owned),
            data: value.to_string(),
        };
        let first = json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"private"},"finish_reason":null}]});
        assert!(validator.accept(event(None, first)).is_err());

        let mut validator = StreamValidator::new(&request, &prepared, "abc");
        let first = json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","prompt_token_ids":[11],"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"stop"}]});
        validator.accept(event(None, first)).unwrap();
        let usage = json!({"id":"chatcmpl-abc","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}});
        validator.accept(event(None, usage.clone())).unwrap();
        assert!(validator.accept(event(None, usage)).is_err());

        let mut validator = StreamValidator::new(&request, &prepared, "abc");
        assert!(validator
            .accept(event(Some("error"), json!({"error":"x"})))
            .is_err());
    }
}
