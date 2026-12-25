use std::collections::{BTreeMap, BTreeSet};

use nanocode_agent_core::{
    TurnUsage,
    events::{
        AgentEvent, AgentEventData, AgentEventKind, AssistantEvent, ModelEvent, ReasoningEvent,
        ToolEvent, ToolStatus,
    },
    input::{Prompt, UserInput},
    session::{ToolOutcome, TranscriptItem},
};
use serde_json::{Value, json};

use crate::acp::protocol::{
    ContentBlock, Cost, EmbeddedResourceBody, PromptCapabilities, RpcError, SessionUpdate,
    ToolCallContent, ToolCallStatus, ToolCallUpdate, ToolKind, UsageUpdate,
};

const CURSOR_PREFIX: &str = "acp-offset:";
const NANO_USD_PER_USD: f64 = 1_000_000_000.0;
const MS_PER_SECOND: u64 = 1_000;
const SECONDS_PER_DAY: u64 = 86_400;
const SECONDS_PER_HOUR: u64 = 3_600;
const SECONDS_PER_MINUTE: u64 = 60;

pub fn prompt_from_blocks(
    blocks: &[ContentBlock],
    capabilities: &PromptCapabilities,
) -> Result<Prompt, RpcError> {
    if blocks.is_empty() {
        return Err(RpcError::invalid_params("prompt must contain at least one content block"));
    }
    let mut parts = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            ContentBlock::Text { text } => {
                parts.push(UserInput::Text { text: text.clone() });
            }
            ContentBlock::Image {
                data, mime_type, ..
            } => {
                if !capabilities.image {
                    return Err(RpcError::invalid_params(
                        "image prompt blocks are not supported by this agent",
                    ));
                }
                if data.trim().is_empty() || mime_type.trim().is_empty() {
                    return Err(RpcError::invalid_params(
                        "image content block requires non-empty data and mimeType",
                    ));
                }
                parts.push(UserInput::Image {
                    image_url: format!("data:{mime_type};base64,{data}"),
                    detail: None,
                });
            }
            ContentBlock::Audio { .. } => {
                return Err(RpcError::invalid_params(
                    "audio prompt blocks are not supported by this agent",
                ));
            }
            ContentBlock::Resource { resource } => {
                if !capabilities.embedded_context {
                    return Err(RpcError::invalid_params(
                        "embedded resource blocks are not supported by this agent",
                    ));
                }
                match &resource.body {
                    EmbeddedResourceBody::Text { text } => {
                        parts.push(UserInput::Text {
                            text: format!(
                                "<resource uri=\"{}\">\n{}\n</resource>",
                                resource.uri, text
                            ),
                        });
                    }
                    EmbeddedResourceBody::Blob { blob } => {
                        let mime = resource.mime_type.as_deref().unwrap_or_default();
                        if mime.starts_with("image/") && capabilities.image && !blob.trim().is_empty()
                        {
                            parts.push(UserInput::Image {
                                image_url: format!("data:{mime};base64,{blob}"),
                                detail: None,
                            });
                        } else {
                            return Err(RpcError::invalid_params(format!(
                                "unsupported binary embedded resource mimeType: {mime}"
                            )));
                        }
                    }
                }
            }
            ContentBlock::ResourceLink {
                uri,
                name,
                title,
                description,
                ..
            } => {
                let mut line = format!("[resource: {name}]({uri})");
                if let Some(title) = title.as_deref().filter(|value| !value.trim().is_empty()) {
                    line.push_str(" - ");
                    line.push_str(title);
                }
                if let Some(description) =
                    description.as_deref().filter(|value| !value.trim().is_empty())
                {
                    line.push_str(": ");
                    line.push_str(description);
                }
                parts.push(UserInput::Text { text: line });
            }
        }
    }
    let prompt = match parts.as_slice() {
        [UserInput::Text { text }] => Prompt::new(text.clone()),
        _ => Prompt::content(parts),
    };
    prompt
        .validate()
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    Ok(prompt)
}

#[must_use]
pub fn classify_tool_kind(name: &str) -> ToolKind {
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "read" | "read_file" | "view_file" | "cat" | "ls" | "list_dir"
    ) || lower.starts_with("read_")
    {
        ToolKind::Read
    } else if matches!(
        lower.as_str(),
        "edit" | "write" | "write_file" | "multiedit" | "notebookedit" | "apply_patch"
    ) || lower.starts_with("write_")
        || lower.starts_with("edit_")
    {
        ToolKind::Edit
    } else if lower.contains("delete") || lower.contains("remove") {
        ToolKind::Delete
    } else if lower.contains("move") || lower.contains("rename") {
        ToolKind::Move
    } else if matches!(lower.as_str(), "glob" | "grep" | "find" | "search" | "rg")
        || lower.contains("search")
        || lower.contains("find")
    {
        ToolKind::Search
    } else if matches!(
        lower.as_str(),
        "bash" | "shell" | "exec" | "exec_command" | "wait" | "run_command"
    ) {
        ToolKind::Execute
    } else if lower.contains("fetch") || lower.contains("web") || lower.contains("http") {
        ToolKind::Fetch
    } else if lower.contains("think") || lower.contains("plan") {
        ToolKind::Think
    } else {
        ToolKind::Other
    }
}

#[derive(Default)]
pub struct TurnStreamMapper {
    streamed_messages: BTreeSet<String>,
    message_calls: BTreeMap<String, u32>,
    announced_tools: BTreeSet<String>,
    last_context_tokens: Option<u64>,
}

impl TurnStreamMapper {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn last_context_tokens(&self) -> Option<u64> {
        self.last_context_tokens
    }

    pub fn map_event(&mut self, event: &AgentEvent) -> Vec<SessionUpdate> {
        if event.kind == AgentEventKind::ModelAttemptRetrying {
            if let Ok(payload) = serde_json::from_str::<Value>(event.payload.get())
                && let Some(call) = payload.get("model_call_index").and_then(Value::as_u64)
            {
                let call = u32::try_from(call).unwrap_or(u32::MAX);
                let dropped: Vec<String> = self
                    .message_calls
                    .iter()
                    .filter(|(_, owner)| **owner == call)
                    .map(|(key, _)| key.clone())
                    .collect();
                for key in dropped {
                    self.message_calls.remove(&key);
                    self.streamed_messages.remove(&key);
                }
            }
            return Vec::new();
        }
        let Ok(data) = event.data() else {
            return Vec::new();
        };
        match data {
            AgentEventData::Assistant(AssistantEvent::Delta(delta)) => {
                if delta.text.is_empty() {
                    return Vec::new();
                }
                let key = message_key(delta.item_id.as_deref(), delta.model_call_index);
                self.message_calls.entry(key.clone()).or_insert(delta.model_call_index);
                self.streamed_messages.insert(key);
                vec![SessionUpdate::AgentMessageChunk {
                    content: ContentBlock::Text { text: delta.text },
                }]
            }
            AgentEventData::Assistant(AssistantEvent::Message(message)) => {
                if message.text.is_empty() {
                    return Vec::new();
                }
                let key = message_key(message.item_id.as_deref(), message.model_call_index);
                if self.streamed_messages.contains(&key) {
                    return Vec::new();
                }
                self.message_calls.entry(key.clone()).or_insert(message.model_call_index);
                self.streamed_messages.insert(key);
                vec![SessionUpdate::AgentMessageChunk {
                    content: ContentBlock::Text { text: message.text },
                }]
            }
            AgentEventData::Reasoning(ReasoningEvent::SummaryDelta(delta)) => {
                if delta.text.is_empty() {
                    return Vec::new();
                }
                vec![SessionUpdate::AgentThoughtChunk {
                    content: ContentBlock::Text { text: delta.text },
                }]
            }
            AgentEventData::Tool(ToolEvent::Call(call)) => {
                let raw_input = serde_json::from_str::<Value>(call.arguments.get()).ok();
                self.announced_tools.insert(call.call_id.clone());
                vec![SessionUpdate::ToolCall {
                    tool_call_id: call.call_id,
                    title: call.tool.clone(),
                    name: Some(call.tool.clone()),
                    kind: classify_tool_kind(&call.tool),
                    status: ToolCallStatus::InProgress,
                    raw_input,
                }]
            }
            AgentEventData::Tool(ToolEvent::Notification(notice)) => {
                if notice.text.is_empty() {
                    return Vec::new();
                }
                vec![SessionUpdate::ToolCallUpdate {
                    update: ToolCallUpdate {
                        tool_call_id: notice.call_id,
                        title: None,
                        name: None,
                        kind: None,
                        status: Some(ToolCallStatus::InProgress),
                        content: Some(vec![ToolCallContent::Content {
                            content: ContentBlock::Text { text: notice.text },
                        }]),
                        raw_input: None,
                        raw_output: None,
                    },
                }]
            }
            AgentEventData::Tool(ToolEvent::Result(result)) => {
                let mut updates = Vec::new();
                if self.announced_tools.insert(result.call_id.clone()) {
                    updates.push(SessionUpdate::ToolCall {
                        tool_call_id: result.call_id.clone(),
                        title: result.tool.clone(),
                        name: Some(result.tool.clone()),
                        kind: classify_tool_kind(&result.tool),
                        status: ToolCallStatus::InProgress,
                        raw_input: None,
                    });
                }
                let status = match result.status {
                    ToolStatus::Completed => ToolCallStatus::Completed,
                    ToolStatus::Failed | ToolStatus::Cancelled => ToolCallStatus::Failed,
                    _ => ToolCallStatus::Failed,
                };
                let text = tool_output_text(&result.result);
                let content = (!text.is_empty()).then(|| {
                    vec![ToolCallContent::Content {
                        content: ContentBlock::Text { text },
                    }]
                });
                let raw_output = (!result.structured_result.is_null())
                    .then_some(result.structured_result);
                updates.push(SessionUpdate::ToolCallUpdate {
                    update: ToolCallUpdate {
                        tool_call_id: result.call_id,
                        title: None,
                        name: None,
                        kind: None,
                        status: Some(status),
                        content,
                        raw_input: None,
                        raw_output,
                    },
                });
                updates
            }
            AgentEventData::Model(ModelEvent::CallCompleted(completed)) => {
                if let Some(usage) = completed.usage {
                    let tokens = usage.input_tokens.saturating_add(usage.output_tokens);
                    if tokens > 0 {
                        self.last_context_tokens = Some(tokens);
                    }
                }
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    #[must_use]
    pub fn fallback_final_message(&self, final_message: &str) -> Option<SessionUpdate> {
        if !self.streamed_messages.is_empty() || final_message.is_empty() {
            return None;
        }
        Some(SessionUpdate::AgentMessageChunk {
            content: ContentBlock::Text {
                text: final_message.to_owned(),
            },
        })
    }
}

#[must_use]
pub fn usage_meta(usage: &TurnUsage) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("inputTokens".to_owned(), json!(usage.input_tokens()));
    map.insert(
        "cachedInputTokens".to_owned(),
        json!(usage.cached_input_tokens()),
    );
    map.insert(
        "cacheWriteInputTokens".to_owned(),
        json!(usage.cache_write_input_tokens()),
    );
    map.insert("outputTokens".to_owned(), json!(usage.output_tokens()));
    map.insert(
        "reasoningOutputTokens".to_owned(),
        json!(usage.reasoning_output_tokens()),
    );
    map.insert("totalTokens".to_owned(), json!(usage.total_tokens()));
    if let Some(cost) = usage.estimated_cost() {
        let usd = cost.amount().nano_usd() as f64 / NANO_USD_PER_USD;
        map.insert("costUsd".to_owned(), json!(usd));
    }
    json!({ "usage": Value::Object(map) })
}

#[must_use]
pub fn usage_update(
    used_tokens: u64,
    context_window_tokens: u64,
    cumulative_nano_usd: Option<u64>,
) -> Option<SessionUpdate> {
    if context_window_tokens == 0 {
        return None;
    }
    let cost = cumulative_nano_usd.map(|nano| Cost {
        amount: nano as f64 / NANO_USD_PER_USD,
        currency: "USD".to_owned(),
    });
    Some(SessionUpdate::UsageUpdate {
        usage: UsageUpdate {
            used: used_tokens,
            size: context_window_tokens,
            cost,
        },
    })
}

#[must_use]
pub fn replay_transcript(items: &[TranscriptItem]) -> Vec<SessionUpdate> {
    let mut updates = Vec::with_capacity(items.len());
    for item in items {
        match item {
            TranscriptItem::User(text) => {
                if !text.trim().is_empty() && !text.trim_start().starts_with("<turn_aborted>") {
                    updates.push(SessionUpdate::UserMessageChunk {
                        content: ContentBlock::Text { text: text.clone() },
                    });
                }
            }
            TranscriptItem::Reasoning(text) => {
                if !text.trim().is_empty() {
                    updates.push(SessionUpdate::AgentThoughtChunk {
                        content: ContentBlock::Text { text: text.clone() },
                    });
                }
            }
            TranscriptItem::Assistant(text) => {
                if !text.is_empty() {
                    updates.push(SessionUpdate::AgentMessageChunk {
                        content: ContentBlock::Text { text: text.clone() },
                    });
                }
            }
            TranscriptItem::Tool {
                call_id,
                name,
                arguments,
                ..
            } => {
                let raw_input = serde_json::from_str::<Value>(arguments)
                    .ok()
                    .or_else(|| (!arguments.is_empty()).then(|| Value::String(arguments.clone())));
                updates.push(SessionUpdate::ToolCall {
                    tool_call_id: call_id.clone(),
                    title: name.clone(),
                    name: Some(name.clone()),
                    kind: classify_tool_kind(name),
                    status: ToolCallStatus::InProgress,
                    raw_input,
                });
            }
            TranscriptItem::ToolResult {
                call_id,
                output,
                outcome,
            } => {
                let status = match outcome {
                    ToolOutcome::Completed => ToolCallStatus::Completed,
                    ToolOutcome::Failed | ToolOutcome::Unknown => ToolCallStatus::Failed,
                };
                let content = (!output.is_empty()).then(|| {
                    vec![ToolCallContent::Content {
                        content: ContentBlock::Text {
                            text: output.clone(),
                        },
                    }]
                });
                updates.push(SessionUpdate::ToolCallUpdate {
                    update: ToolCallUpdate {
                        tool_call_id: call_id.clone(),
                        title: None,
                        name: None,
                        kind: None,
                        status: Some(status),
                        content,
                        raw_input: None,
                        raw_output: None,
                    },
                });
            }
        }
    }
    updates
}

#[must_use]
pub fn encode_cursor(offset: usize) -> String {
    format!("{CURSOR_PREFIX}{offset}")
}

pub fn decode_cursor(cursor: &str) -> Result<usize, RpcError> {
    let rest = cursor
        .strip_prefix(CURSOR_PREFIX)
        .ok_or_else(|| RpcError::invalid_params("invalid session/list cursor"))?;
    rest.parse::<usize>()
        .map_err(|_| RpcError::invalid_params("invalid session/list cursor"))
}

#[must_use]
pub fn format_unix_ms_iso8601(ms: u64) -> String {
    let total_secs = ms / MS_PER_SECOND;
    let days = (total_secs / SECONDS_PER_DAY) as i64;
    let rem = total_secs % SECONDS_PER_DAY;
    let hour = rem / SECONDS_PER_HOUR;
    let minute = (rem % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE;
    let second = rem % SECONDS_PER_MINUTE;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

fn message_key(item_id: Option<&str>, model_call_index: u32) -> String {
    match item_id {
        Some(id) => id.to_owned(),
        None => format!("call-{model_call_index}"),
    }
}

fn tool_output_text(body: &nanocode_tool_contracts::ToolOutputBody) -> String {
    use nanocode_tool_contracts::{ToolOutputBody, ToolOutputContent};

    match body {
        ToolOutputBody::Text(text) => text.clone(),
        ToolOutputBody::Content(items) => {
            let mut joined = String::new();
            for item in items {
                if let ToolOutputContent::InputText { text } = item {
                    if !joined.is_empty() && !text.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(text);
                }
            }
            joined
        }
    }
}
