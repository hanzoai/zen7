//! Native Rust HTTP client for `hanzo-engine` OpenAI-compatible endpoints
//! (`/v1/chat/completions` and `/v1/models`).
//!
//! Zero Python dependencies; supports deterministic decoding parameters (`model`,
//! `temperature`, `max_tokens`, `seed`, `reasoning_effort`, `zen7_loop_passes`),
//! fresh-session cache-bust nonces, non-streaming and SSE streaming (`ttft_ms`),
//! and full response telemetry.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fmt;
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Default local `hanzo-engine` base URL.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:36900";

/// Errors produced by [`EngineClient`].
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid loop_passes {0}: expected 1, 2, or 3")]
    InvalidLoopPasses(u8),
    #[error("hanzo-engine HTTP {status} from {url}: {body}")]
    HttpStatus {
        status: u16,
        url: String,
        body: String,
    },
    #[error("hanzo-engine request timed out after {elapsed_ms:.1} ms ({url})")]
    Timeout { url: String, elapsed_ms: f64 },
    #[error("hanzo-engine transport error ({url}): {message}")]
    Transport { url: String, message: String },
    #[error("invalid response payload from {url}: {message}")]
    InvalidResponse { url: String, message: String },
}

/// Optional reasoning effort setting passed to OpenAI-compatible endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
}

/// Single chat message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
            name: None,
            tool_calls: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
            name: None,
            tool_calls: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            name: None,
            tool_calls: None,
        }
    }
}

/// OpenAI-format tool call returned by `hanzo-engine`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    pub function: ToolFunctionCall,
}

/// Function name and arguments payload inside a [`ToolCall`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolFunctionCall {
    pub name: String,
    /// OpenAI endpoints typically return a JSON-encoded string; some native endpoints return a JSON object.
    #[serde(default)]
    pub arguments: Value,
}

impl ToolFunctionCall {
    /// Parse `arguments` into a structured [`Value`], decoding JSON strings transparently.
    pub fn parsed_arguments(&self) -> Result<Value, serde_json::Error> {
        match &self.arguments {
            Value::String(s) if !s.trim().is_empty() => serde_json::from_str(s),
            Value::String(_) => Ok(json!({})),
            other => Ok(other.clone()),
        }
    }
}

/// Chat completion request sent to `hanzo-engine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: f64,
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Optional Zen 7 recurrent loop depth (1, 2, or 3).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zen7_loop_passes: Option<u8>,
    /// When true, attaches a fresh cache-bust nonce to defeat KV prefix reuse.
    #[serde(default)]
    pub fresh_session: bool,
    /// Explicit cache-bust nonce (if `None` and `fresh_session == true`, one is generated).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_bust_nonce: Option<String>,
    /// Optional OpenAI function tool catalog.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    /// When true, requests SSE streaming to measure genuine token-level `ttft_ms`.
    #[serde(default)]
    pub stream: bool,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            temperature: 0.0,
            max_tokens: 256,
            seed: None,
            reasoning_effort: None,
            enable_thinking: None,
            zen7_loop_passes: None,
            fresh_session: false,
            cache_bust_nonce: None,
            tools: None,
            stream: false,
        }
    }
}

/// Token usage counts parsed from `/v1/chat/completions`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
}

/// Full structured response and timing telemetry from `hanzo-engine`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatResponse {
    pub model: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    /// `<think>{reasoning}</think>\n{content}` when reasoning is present, else `content`.
    pub combined_output: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: TokenUsage,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub empty: bool,
    pub timeout: bool,
    pub cache_bust_nonce: Option<String>,
}

/// Model descriptor returned by `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub owned_by: Option<String>,
}

/// Native Rust HTTP client targeting `hanzo-engine`.
#[derive(Clone)]
pub struct EngineClient {
    base_url: String,
    api_key: Option<String>,
    timeout: Duration,
    agent: ureq::Agent,
}

impl fmt::Debug for EngineClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineClient")
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &self.api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Normalize user-supplied base URL or full `/v1/chat/completions` URL into a clean root URL.
pub fn normalize_base_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim().trim_end_matches('/');
    for suffix in ["/v1/chat/completions", "/v1/models", "/v1"] {
        if let Some(stripped) = trimmed.strip_suffix(suffix) {
            return stripped.trim_end_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

fn generate_cache_bust_nonce() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("zen7-fresh-{nanos:x}-{seq:06x}")
}

impl EngineClient {
    /// Construct a new `EngineClient`. Accepts either a base URL (`http://127.0.0.1:36900`)
    /// or a full `/v1/chat/completions` URL.
    pub fn new(
        endpoint: impl AsRef<str>,
        api_key: Option<String>,
        timeout: Duration,
    ) -> Self {
        let base_url = normalize_base_url(endpoint.as_ref());
        let cleaned_key = api_key.and_then(|k| {
            let t = k.trim().to_string();
            if t.is_empty() {
                None
            } else {
                Some(t)
            }
        });
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(timeout.min(Duration::from_secs(15)))
            .timeout_read(timeout)
            .timeout_write(timeout)
            .build();
        Self {
            base_url,
            api_key: cleaned_key,
            timeout,
            agent,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn chat_completions_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    pub fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url)
    }

    /// List models served by `hanzo-engine` (`GET /v1/models`).
    pub fn list_models(&self) -> Result<Vec<ModelInfo>, EngineError> {
        let url = self.models_url();
        let t0 = Instant::now();
        let mut req = self.agent.get(&url).set("Accept", "application/json");
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }

        let resp = match req.call() {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let body = r.into_string().unwrap_or_default();
                return Err(EngineError::HttpStatus {
                    status: code,
                    url,
                    body,
                });
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(classify_transport_error(url, t, t0.elapsed()));
            }
        };

        let val: Value = resp
            .into_json()
            .map_err(|e| EngineError::InvalidResponse {
                url: url.clone(),
                message: e.to_string(),
            })?;

        let data = val
            .get("data")
            .and_then(Value::as_array)
            .ok_or_else(|| EngineError::InvalidResponse {
                url: url.clone(),
                message: "missing `data` array in /v1/models response".to_string(),
            })?;

        let mut models = Vec::with_capacity(data.len());
        for entry in data {
            let info: ModelInfo =
                serde_json::from_value(entry.clone()).map_err(|e| EngineError::InvalidResponse {
                    url: url.clone(),
                    message: e.to_string(),
                })?;
            models.push(info);
        }
        Ok(models)
    }

    /// Execute `POST /v1/chat/completions` with full telemetry.
    pub fn chat_completions(&self, request: &ChatRequest) -> Result<ChatResponse, EngineError> {
        if let Some(passes) = request.zen7_loop_passes {
            if !(1..=3).contains(&passes) {
                return Err(EngineError::InvalidLoopPasses(passes));
            }
        }

        let nonce = if let Some(explicit) = &request.cache_bust_nonce {
            Some(explicit.clone())
        } else if request.fresh_session {
            Some(generate_cache_bust_nonce())
        } else {
            None
        };

        let mut payload = json!({
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": request.stream,
        });

        let obj = payload.as_object_mut().expect("json object");
        if let Some(seed) = request.seed {
            obj.insert("seed".to_string(), json!(seed));
        }
        if let Some(effort) = request.reasoning_effort {
            obj.insert("reasoning_effort".to_string(), json!(effort));
        }
        if let Some(thinking) = request.enable_thinking {
            obj.insert(
                "chat_template_kwargs".to_string(),
                json!({ "enable_thinking": thinking }),
            );
        }
        if let Some(passes) = request.zen7_loop_passes {
            obj.insert("zen7_loop_passes".to_string(), json!(passes));
        }
        if let Some(ref n) = nonce {
            obj.insert("cache_bust_nonce".to_string(), json!(n));
        }
        if let Some(ref tools) = request.tools {
            if !tools.is_empty() {
                obj.insert("tools".to_string(), json!(tools));
            }
        }
        if request.stream {
            obj.insert("stream_options".to_string(), json!({ "include_usage": true }));
        }

        let url = self.chat_completions_url();
        let t0 = Instant::now();
        let mut req = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .set(
                "Accept",
                if request.stream {
                    "text/event-stream"
                } else {
                    "application/json"
                },
            );
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        if let Some(passes) = request.zen7_loop_passes {
            req = req.set("X-Zen7-Loop-Passes", &passes.to_string());
        }
        if let Some(ref n) = nonce {
            req = req.set("X-Zen7-Cache-Bust", n);
        }

        let resp = match req.send_json(payload) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let body = r.into_string().unwrap_or_default();
                return Err(EngineError::HttpStatus {
                    status: code,
                    url,
                    body,
                });
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(classify_transport_error(url, t, t0.elapsed()));
            }
        };

        if request.stream {
            parse_sse_response(resp, &request.model, t0, nonce, &url)
        } else {
            let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let body: Value = resp
                .into_json()
                .map_err(|e| EngineError::InvalidResponse {
                    url: url.clone(),
                    message: e.to_string(),
                })?;
            let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
            parse_json_response(&body, &request.model, latency_ms, ttft_ms, nonce)
        }
    }

    /// Execute `POST /v1/chat/completions`, converting timeouts into a structured
    /// [`ChatResponse`] with `timeout = true` and `empty = true` so batch evals can record
    /// timeout rates without aborting the entire run.
    pub fn chat_completions_tolerant(&self, request: &ChatRequest) -> Result<ChatResponse, EngineError> {
        match self.chat_completions(request) {
            Ok(resp) => Ok(resp),
            Err(EngineError::Timeout { elapsed_ms, .. }) => Ok(ChatResponse {
                model: request.model.clone(),
                content: String::new(),
                reasoning_content: None,
                combined_output: String::new(),
                tool_calls: Vec::new(),
                finish_reason: Some("timeout".to_string()),
                usage: TokenUsage::default(),
                latency_ms: elapsed_ms,
                ttft_ms: elapsed_ms,
                empty: true,
                timeout: true,
                cache_bust_nonce: request.cache_bust_nonce.clone(),
            }),
            Err(other) => Err(other),
        }
    }
}

fn classify_transport_error(url: String, err: ureq::Transport, elapsed: Duration) -> EngineError {
    let msg = err.to_string();
    let lower = msg.to_lowercase();
    let is_timeout = matches!(err.kind(), ureq::ErrorKind::Io)
        && (lower.contains("timed out") || lower.contains("timeout") || lower.contains("would block"));
    if is_timeout {
        EngineError::Timeout {
            url,
            elapsed_ms: elapsed.as_secs_f64() * 1000.0,
        }
    } else {
        EngineError::Transport { url, message: msg }
    }
}

fn extract_usage(body: &Value) -> TokenUsage {
    let Some(u) = body.get("usage").and_then(Value::as_object) else {
        return TokenUsage::default();
    };
    let prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
    let completion_tokens = u
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total_tokens = u
        .get("total_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(prompt_tokens + completion_tokens);
    let reasoning_tokens = u
        .get("reasoning_tokens")
        .and_then(Value::as_u64)
        .or_else(|| {
            u.get("completion_tokens_details")
                .and_then(Value::as_object)
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_u64)
        })
        .unwrap_or(0);
    TokenUsage {
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        total_tokens,
    }
}

fn parse_json_response(
    body: &Value,
    requested_model: &str,
    latency_ms: f64,
    ttft_ms: f64,
    cache_bust_nonce: Option<String>,
) -> Result<ChatResponse, EngineError> {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(requested_model)
        .to_string();
    let usage = extract_usage(body);

    let first_choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first());

    let Some(choice) = first_choice else {
        return Ok(ChatResponse {
            model,
            content: String::new(),
            reasoning_content: None,
            combined_output: String::new(),
            tool_calls: Vec::new(),
            finish_reason: None,
            usage,
            latency_ms,
            ttft_ms,
            empty: true,
            timeout: false,
            cache_bust_nonce,
        });
    };

    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let msg = choice.get("message").unwrap_or(&Value::Null);
    let content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let reasoning_content = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let tool_calls: Vec<ToolCall> = msg
        .get("tool_calls")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let combined_output = match &reasoning_content {
        Some(r) => format!("<think>{r}</think>\n{content}"),
        None => content.clone(),
    };
    let empty = content.trim().is_empty() && tool_calls.is_empty();

    Ok(ChatResponse {
        model,
        content,
        reasoning_content,
        combined_output,
        tool_calls,
        finish_reason,
        usage,
        latency_ms,
        ttft_ms,
        empty,
        timeout: false,
        cache_bust_nonce,
    })
}

fn parse_sse_response(
    resp: ureq::Response,
    requested_model: &str,
    t0: Instant,
    cache_bust_nonce: Option<String>,
    url: &str,
) -> Result<ChatResponse, EngineError> {
    let reader = BufReader::new(resp.into_reader());
    let mut model = requested_model.to_string();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason: Option<String> = None;
    let mut usage = TokenUsage::default();
    let mut ttft_ms: Option<f64> = None;

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| {
            let lower = e.to_string().to_lowercase();
            if lower.contains("timed out") || lower.contains("timeout") {
                EngineError::Timeout {
                    url: url.to_string(),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            } else {
                EngineError::Transport {
                    url: url.to_string(),
                    message: e.to_string(),
                }
            }
        })?;
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = data.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if let Some(m) = chunk.get("model").and_then(Value::as_str) {
            model = m.to_string();
        }
        if chunk.get("usage").is_some() {
            usage = extract_usage(&chunk);
        }
        if let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    if !c.is_empty() && ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    content.push_str(c);
                }
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    if !r.is_empty() && ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    reasoning.push_str(r);
                }
            }
        }
    }

    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft_ms.unwrap_or(latency_ms);
    let reasoning_content = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    let combined_output = match &reasoning_content {
        Some(r) => format!("<think>{r}</think>\n{content}"),
        None => content.clone(),
    };
    let empty = content.trim().is_empty();

    Ok(ChatResponse {
        model,
        content,
        reasoning_content,
        combined_output,
        tool_calls: Vec::new(),
        finish_reason,
        usage,
        latency_ms,
        ttft_ms,
        empty,
        timeout: false,
        cache_bust_nonce,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_base_url_strips_openai_suffixes() {
        assert_eq!(
            normalize_base_url("http://127.0.0.1:36900/v1/chat/completions"),
            "http://127.0.0.1:36900"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:36900/v1/models/"),
            "http://127.0.0.1:36900"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:36900/"),
            "http://127.0.0.1:36900"
        );
    }

    #[test]
    fn engine_client_debug_redacts_api_key() {
        let client = EngineClient::new(
            "http://127.0.0.1:36900",
            Some("sk-super-secret-value".to_string()),
            Duration::from_secs(5),
        );
        let rendered = format!("{client:?}");
        assert!(!rendered.contains("sk-super-secret-value"));
        assert!(rendered.contains("[REDACTED]"));
    }

    #[test]
    fn chat_completions_rejects_invalid_loop_passes() {
        let client = EngineClient::new("http://127.0.0.1:1", None, Duration::from_secs(1));
        let mut req = ChatRequest::new("zen7", vec![ChatMessage::user("hi")]);
        req.zen7_loop_passes = Some(4);
        assert!(matches!(
            client.chat_completions(&req),
            Err(EngineError::InvalidLoopPasses(4))
        ));
    }
}
