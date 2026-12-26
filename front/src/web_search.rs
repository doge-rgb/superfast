//! Claude Code sends WebSearch as a separate Anthropic Messages request.
use crate::http::{write_json_response, HttpRequest, SseWriter};
use crate::json::{json_quote, JsonVal};
use std::io::{self, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};

const PREFIX: &str = "Perform a web search for the query:";
const USAGE: &str = r#"{"input_tokens":0,"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"server_tool_use":{"web_search_requests":1}}"#;

pub struct Search<'a> {
    query: String,
    tool: &'a JsonVal,
}

impl<'a> Search<'a> {
    pub fn from_request(root: &'a JsonVal) -> Option<Self> {
        let tool = root.get("tools")?.as_arr()?.iter().find(|t| {
            t.get("type")
                .and_then(JsonVal::as_str)
                .is_some_and(|s| s.starts_with("web_search_"))
        })?;
        let last = root.get("messages")?.as_arr()?.last()?;
        if last.get("role")?.as_str()? != "user" {
            return None;
        }
        let text = match last.get("content")? {
            JsonVal::Str(s) => s.clone(),
            JsonVal::Arr(blocks) => blocks
                .iter()
                .filter(|b| b.get("type").and_then(JsonVal::as_str) == Some("text"))
                .filter_map(|b| b.get("text")?.as_str())
                .collect(),
            _ => return None,
        };
        let query = text.trim().strip_prefix(PREFIX)?.trim();
        (!query.is_empty()).then(|| Self {
            query: query.into(),
            tool,
        })
    }

    fn run(&self) -> Option<JsonVal> {
        if std::env::var_os("OFFLINE").as_deref() == Some("1".as_ref()) {
            return None;
        }
        let domains = |key| {
            self.tool
                .get(key)
                .filter(|v| v.as_arr().is_some())
                .unwrap_or(&JsonVal::Null)
        };
        let limit = self
            .tool
            .get("max_results")
            .and_then(JsonVal::as_i64)
            .unwrap_or(5)
            .clamp(1, 10);
        // Never place conversation history, headers or the query in process arguments.
        let params = format!(
            r#"{{"query":{},"allowed_domains":{},"blocked_domains":{},"max_results":{limit}}}"#,
            json_quote(&self.query),
            domains("allowed_domains"),
            domains("blocked_domains")
        );
        let python =
            std::env::var_os("SF_WEBSEARCH_PYTHON").filter(|s| !s.is_empty() && s != "python3");
        for exe in python.into_iter().chain(std::iter::once("python3".into())) {
            let Ok(mut child) = Command::new(exe)
                .args(["-I", "-c", include_str!("web_search.py")])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            else {
                continue;
            };
            let sent = child.stdin.take()?.write_all(params.as_bytes());
            let output = child.wait_with_output().ok()?;
            // Fall back to python3 only when the interpreter or ddgs is missing.
            if output.status.code() == Some(78) {
                continue;
            }
            if sent.is_err() || !output.status.success() {
                return None;
            }
            return JsonVal::parse(std::str::from_utf8(&output.stdout).ok()?).ok();
        }
        None
    }

    pub fn respond(
        &self,
        req: &HttpRequest,
        stream: &mut TcpStream,
        model: &str,
        streaming: bool,
        id: u64,
    ) -> io::Result<bool> {
        // Keep IDs distinct across restarts as well as concurrent requests.
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let id = (epoch.as_secs() as u128) << 64 | id as u128;
        let rows = self.run();
        let (results, text) = render_results(rows.as_ref().and_then(JsonVal::as_arr));
        let input = format!(r#"{{"query":{}}}"#, json_quote(&self.query));
        let tool = |args: &str| {
            format!(
                r#"{{"type":"server_tool_use","id":"srvtoolu_{id:024x}","name":"web_search","input":{args}}}"#
            )
        };
        let result = format!(
            r#"{{"type":"web_search_tool_result","tool_use_id":"srvtoolu_{id:024x}","content":{results}}}"#
        );
        let text = json_quote(&text);
        let message = |content: &str, stop: &str| {
            format!(
                r#"{{"id":"msg_{id:024x}","type":"message","role":"assistant","model":{},"content":[{content}],"stop_reason":{stop},"stop_sequence":null,"usage":{USAGE}}}"#,
                json_quote(model)
            )
        };
        if !streaming {
            let content = format!(
                r#"{},{result},{{"type":"text","text":{text}}}"#,
                tool(&input)
            );
            write_json_response(
                stream,
                "200 OK",
                &message(&content, r#""end_turn""#),
                req.keep_alive,
            )?;
            return Ok(false);
        }

        let mut sse = SseWriter::start(stream, req.http_11, req.keep_alive)?;
        sse.send_event(
            "message_start",
            &format!(
                r#"{{"type":"message_start","message":{}}}"#,
                message("", "null")
            ),
        )?;
        let input_delta = format!(
            r#"{{"type":"input_json_delta","partial_json":{}}}"#,
            json_quote(&input)
        );
        let text_delta = format!(r#"{{"type":"text_delta","text":{text}}}"#);
        let blocks = [
            (tool("{}"), Some(input_delta)),
            (result, None),
            (r#"{"type":"text","text":""}"#.into(), Some(text_delta)),
        ];
        for (index, (block, delta)) in blocks.into_iter().enumerate() {
            sse.send_event(
                "content_block_start",
                &format!(
                    r#"{{"type":"content_block_start","index":{index},"content_block":{block}}}"#
                ),
            )?;
            if let Some(delta) = delta {
                sse.send_event(
                    "content_block_delta",
                    &format!(r#"{{"type":"content_block_delta","index":{index},"delta":{delta}}}"#),
                )?;
            }
            sse.send_event(
                "content_block_stop",
                &format!(r#"{{"type":"content_block_stop","index":{index}}}"#),
            )?;
        }
        sse.send_event("message_delta", &format!(
            r#"{{"type":"message_delta","delta":{{"stop_reason":"end_turn","stop_sequence":null}},"usage":{USAGE}}}"#
        ))?;
        sse.send_event("message_stop", r#"{"type":"message_stop"}"#)?;
        sse.finish()?;
        Ok(!req.http_11)
    }
}

fn render_results(rows: Option<&[JsonVal]>) -> (String, String) {
    let Some(rows) = rows else {
        return (
            r#"{"type":"web_search_tool_result_error","error_code":"unavailable"}"#.into(),
            "Web search failed: unavailable".into(),
        );
    };
    let mut blocks = Vec::new();
    let mut texts = Vec::new();
    for row in rows {
        let field = |k| row.get(k).and_then(JsonVal::as_str).unwrap_or_default();
        let (title, url, snippet) = (field("title"), field("url"), field("snippet"));
        if url.is_empty() {
            continue;
        }
        blocks.push(format!(
            r#"{{"type":"web_search_result","title":{},"url":{},"encrypted_content":"","page_age":null}}"#,
            json_quote(title), json_quote(url)
        ));
        texts.push(format!("{title}\n{url}\n{snippet}"));
    }
    if texts.is_empty() {
        texts.push("No results found.".into());
    }
    (format!("[{}]", blocks.join(",")), texts.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_nested_user_searches_bypass_inference() {
        let raw = r#"{"tools":[{"name":"WebSearch"},{"type":"web_search_20250305"}],
            "messages":[{"role":"user","content":[
            {"type":"text","text":" Perform a web search "},
            {"type":"text","text":"for the query: 黎曼猜想 "},
            {"type":"tool_result","text":"ignore"}]}]}"#;
        let root = JsonVal::parse(raw).unwrap();
        assert_eq!(Search::from_request(&root).unwrap().query, "黎曼猜想");
        for modified in [
            raw.replace("web_search_20250305", "custom"),
            raw.replace("user", "assistant"),
            raw.replace("Perform", "Please perform"),
            raw.replace("黎曼猜想", ""),
        ] {
            assert!(Search::from_request(&JsonVal::parse(&modified).unwrap()).is_none());
        }
    }

    #[test]
    fn results_include_snippets_only_in_text() {
        let row =
            JsonVal::parse(r#"{"title":"a \"quote\"","url":"https://one.test","snippet":"abc"}"#)
                .unwrap();
        let (blocks, text) = render_results(Some(&[row]));
        let parsed = JsonVal::parse(&blocks).unwrap();
        let block = &parsed.as_arr().unwrap()[0];
        assert!(block.get("page_age").unwrap().is_null());
        assert_eq!(block.get("encrypted_content").unwrap().as_str(), Some(""));
        assert!(block.get("snippet").is_none());
        assert_eq!(text, "a \"quote\"\nhttps://one.test\nabc");
        assert_eq!(
            render_results(Some(&[])),
            ("[]".into(), "No results found.".into())
        );
        assert!(render_results(None).0.contains("unavailable"));
    }
}
