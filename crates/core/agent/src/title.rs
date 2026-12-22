use crate::input::{PromptMessage, PromptMessageRole};
use serde_json::{Value, json};

pub const INSTRUCTIONS: &str = include_str!("../prompts/session_title.md");
const LANGUAGE: &str = "Write the title in the predominant language of the session \u{2014} a stray word or code token in another language doesn't change it, and neither does the English of these instructions.";
const RECENT: &str = "When the session has moved on from where it started, name what it is about now, judged by its most recent messages.";
const MIN_CHARS: usize = 10;

#[must_use]
pub fn input(content: &str) -> Option<String> {
    let content = content.trim();
    (content.chars().count() >= MIN_CHARS)
        .then(|| format!("<session>\n{content}\n</session>\n\n{RECENT} {LANGUAGE}"))
}

#[must_use]
pub fn transcript(messages: &[PromptMessage]) -> String {
    messages
        .iter()
        .map(|message| {
            let speaker = match message.role() {
                PromptMessageRole::User => "User",
                PromptMessageRole::Assistant => "Assistant",
            };
            format!("{speaker}: {}", message.content())
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[must_use]
pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": false,
    })
}

#[must_use]
pub fn parse(text: &str) -> Option<String> {
    serde_json::from_str::<Value>(text)
        .ok()?
        .get("title")?
        .as_str()
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .map(str::to_owned)
}
