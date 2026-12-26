//! Qwen4 requests and generated calls, shared by all three wire protocols.
use crate::ffi::{
    LoadedEngine, QWEN4_TOK_IM_END, QWEN4_TOK_IM_START, QWEN4_TOK_THINK_END, QWEN4_TOK_THINK_START,
    QWEN4_TOK_TOOL_END, QWEN4_TOK_TOOL_START,
};
use crate::json::{json_quote, JsonVal};
use std::collections::HashMap;
use std::fmt::Write;

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";

#[derive(Clone, Debug, PartialEq, Default)]
pub struct ChatTurn {
    pub role: &'static str,
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<Call>,
    pub result_id: Option<String>,
}

impl ChatTurn {
    pub fn new(role: &'static str, content: String) -> Self {
        Self {
            role,
            content,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: JsonVal,
}

fn field<'a>(v: &'a JsonVal, k: &str) -> Option<&'a str> {
    v.get(k)?.as_str()
}

impl Call {
    fn from_item(item: &JsonVal) -> Result<Self, String> {
        let f = item.get("function").unwrap_or(item);
        let name = field(f, "name")
            .filter(|s| !s.is_empty())
            .ok_or("tool call missing name")?;
        let args = match f.get("arguments").or_else(|| f.get("input")) {
            None | Some(JsonVal::Null) => JsonVal::Obj(vec![]),
            Some(JsonVal::Str(s)) if s.trim().is_empty() => JsonVal::Obj(vec![]),
            Some(JsonVal::Str(s)) => JsonVal::parse(s)?,
            Some(v) => v.clone(),
        };
        if !matches!(args, JsonVal::Obj(_)) {
            return Err(format!("arguments for {name} must be an object"));
        }
        Ok(Self {
            id: field(item, "call_id")
                .or_else(|| field(item, "id"))
                .unwrap_or_default()
                .into(),
            name: name.into(),
            args,
        })
    }

    fn body(&self) -> String {
        let mut body = format!("<function={}>\n", self.name);
        if let JsonVal::Obj(args) = &self.args {
            for (key, value) in args {
                let _ = writeln!(body, "<parameter={key}>");
                match value {
                    JsonVal::Str(s) => body.push_str(s),
                    other => {
                        let _ = write!(body, "{other}");
                    }
                }
                body.push_str("\n</parameter>\n");
            }
        }
        body.push_str("</function>\n");
        body
    }

    pub fn chat_json(&self, index: Option<usize>) -> String {
        let ix = index.map(|i| format!("\"index\":{i},")).unwrap_or_default();
        format!(
            "{{{ix}\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_quote(&self.id),
            json_quote(&self.name),
            json_quote(&self.args.to_string())
        )
    }

    pub fn anthropic_json(&self, start: bool) -> String {
        let input = if start {
            "{}".into()
        } else {
            self.args.to_string()
        };
        format!(
            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input}}}",
            json_quote(&self.id),
            json_quote(&self.name)
        )
    }

    pub fn response_json(&self, start: bool) -> String {
        let (status, args) = if start {
            ("in_progress", String::new())
        } else {
            ("completed", self.args.to_string())
        };
        format!("{{\"id\":\"fc_{}\",\"type\":\"function_call\",\"status\":\"{status}\",\"call_id\":{},\"name\":{},\"arguments\":{}}}",
                self.id,json_quote(&self.id),json_quote(&self.name),json_quote(&args))
    }
}

pub fn text(val: &JsonVal) -> Result<String, String> {
    match val {
        JsonVal::Null => Ok(String::new()),
        JsonVal::Str(s) => Ok(s.clone()),
        JsonVal::Arr(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if matches!(
                    field(p, "type"),
                    None | Some("text" | "input_text" | "output_text" | "summary_text")
                ) {
                    if let Some(s) = field(p, "text").or_else(|| field(p, "content")) {
                        out.push_str(s);
                    }
                }
            }
            Ok(out)
        }
        _ => Err("message content must be a string, array of content blocks, or null".into()),
    }
}

fn result(item: &JsonVal) -> Result<ChatTurn, String> {
    let content = item
        .get("output")
        .or_else(|| item.get("content"))
        .unwrap_or(&JsonVal::Null);
    let mut turn = ChatTurn::new("tool", text(content)?);
    turn.result_id = ["tool_use_id", "tool_call_id", "call_id", "id"]
        .iter()
        .find_map(|key| field(item, key))
        .map(str::to_string);
    if item.get("is_error").and_then(JsonVal::as_bool) == Some(true) {
        turn.content.insert_str(0, "Error: ");
    }
    Ok(turn)
}

// A Responses message and its adjacent function_call items form one assistant turn.
pub fn append_messages(turns: &mut Vec<ChatTurn>, items: &[JsonVal]) -> Result<(), String> {
    for m in items {
        if let Some(s) = m.as_str() {
            turns.push(ChatTurn::new("user", s.into()));
            continue;
        }
        match field(m, "type") {
            Some("function_call") => {
                if turns.last().map(|t| t.role) != Some("assistant") {
                    turns.push(ChatTurn::new("assistant", String::new()));
                }
                turns.last_mut().unwrap().calls.push(Call::from_item(m)?);
                continue;
            }
            Some("function_call_output") => {
                turns.push(result(m)?);
                continue;
            }
            Some("reasoning") => {
                let mut t = ChatTurn::new("assistant", String::new());
                t.reasoning = text(m.get("summary").unwrap_or(&JsonVal::Null))?;
                turns.push(t);
                continue;
            }
            _ => {}
        }
        let role = match field(m, "role") {
            Some("developer" | "system") => "system",
            Some("assistant") => "assistant",
            Some("tool" | "function") => {
                turns.push(result(m)?);
                continue;
            }
            _ => "user",
        };
        let content = m.get("content").unwrap_or(&JsonVal::Null);
        let mut turn = ChatTurn::new(role, text(content)?);
        let parts = content.as_arr().unwrap_or_default();
        if role == "assistant" {
            if let Some(r) = m.get("reasoning_content").or_else(|| m.get("reasoning")) {
                turn.reasoning = text(r)?;
            }
            for part in parts {
                match field(part, "type") {
                    Some("thinking") => turn
                        .reasoning
                        .push_str(field(part, "thinking").unwrap_or_default()),
                    Some("tool_use") => turn.calls.push(Call::from_item(part)?),
                    _ => {}
                }
            }
            for call in m
                .get("tool_calls")
                .and_then(JsonVal::as_arr)
                .unwrap_or_default()
            {
                turn.calls.push(Call::from_item(call)?);
            }
            if let Some(prev) = turns.last_mut() {
                if prev.role == "assistant"
                    && prev.content.is_empty()
                    && prev.calls.is_empty()
                    && turn.reasoning.is_empty()
                {
                    turn.reasoning = std::mem::take(&mut prev.reasoning);
                    turns.pop();
                }
            }
        } else if role == "user" {
            let start = turns.len();
            for part in parts
                .iter()
                .filter(|p| field(p, "type") == Some("tool_result"))
            {
                turns.push(result(part)?);
            }
            if turns.len() > start && turn.content.is_empty() {
                continue;
            }
        }
        turns.push(turn);
    }
    // Like encoding_qwen4.py, only reorder a contiguous run when ALL IDs resolve.
    let mut order = HashMap::new();
    let mut i = 0;
    while i < turns.len() {
        if turns[i].role == "assistant" {
            order.clear();
            for (index, call) in turns[i].calls.iter().enumerate() {
                if !call.id.is_empty() {
                    order.entry(call.id.clone()).or_insert(index);
                }
            }
        }
        if turns[i].role != "tool" {
            i += 1;
            continue;
        }
        let start = i;
        while i < turns.len() && turns[i].role == "tool" {
            i += 1;
        }
        let rank = |t: &ChatTurn| t.result_id.as_ref().and_then(|id| order.get(id)).copied();
        let run = &mut turns[start..i];
        if run.iter().all(|t| rank(t).is_some()) {
            run.sort_by_key(rank);
        }
    }
    Ok(())
}

const HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

#[derive(Default, Debug, PartialEq, Clone)]
pub struct Tools {
    functions: Vec<JsonVal>,
    required: bool,
}

impl Tools {
    pub fn new(root: &JsonVal) -> Self {
        let mut tools = Self::default();
        let choice = root.get("tool_choice").unwrap_or(&JsonVal::Null);
        let mode = choice.as_str().or_else(|| field(choice, "type"));
        if mode == Some("none") {
            return tools;
        }
        let forced = field(choice.get("function").unwrap_or(choice), "name");
        tools.required = forced.is_some() || matches!(mode, Some("any" | "required"));
        for spec in root
            .get("tools")
            .and_then(JsonVal::as_arr)
            .unwrap_or_default()
        {
            if !matches!(field(spec, "type"), None | Some("function" | "custom")) {
                continue;
            }
            let f = spec.get("function").unwrap_or(spec);
            let Some(name) = field(f, "name").filter(|s| !s.is_empty()) else {
                continue;
            };
            if forced.is_some_and(|chosen| chosen != name) {
                continue;
            }
            let mut properties = vec![("name".into(), JsonVal::Str(name.into()))];
            if let Some(d) = field(f, "description") {
                properties.push(("description".into(), JsonVal::Str(d.into())));
            }
            let schema = f
                .get("parameters")
                .or_else(|| f.get("input_schema"))
                .cloned()
                .unwrap_or_else(|| {
                    JsonVal::Obj(vec![("type".into(), JsonVal::Str("object".into()))])
                });
            properties.push(("parameters".into(), schema));
            if let Some(strict) = f.get("strict") {
                properties.push(("strict".into(), strict.clone()));
            }
            tools.functions.push(JsonVal::Obj(properties));
        }
        tools
    }

    pub fn enabled(&self) -> bool {
        !self.functions.is_empty()
    }

    // Keep every data segment separate from protocol IDs. In particular, an
    // im_end inside a file, schema, or argument must never terminate a turn.
    fn render(
        &self,
        turns: &[ChatTurn],
        thinking: bool,
        mut ordinary: impl FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<Vec<i32>, String> {
        let mut ids = Vec::new();
        let effort = if thinking { "high" } else { "off" };
        ids.push(QWEN4_TOK_IM_START);
        ids.extend(ordinary("system\n")?);
        ids.extend(ordinary(&format!("Reasoning effort is set to {effort}."))?);
        if self.enabled() {
            ids.extend(ordinary("\n\n")?);
            ids.extend(ordinary(HEADER)?);
            for f in &self.functions {
                ids.extend(ordinary(&format!(
                    "{{\"type\": \"function\", \"function\": {f}}}"
                ))?);
                ids.extend(ordinary("\n")?);
            }
            ids.extend(ordinary(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            )?);
            ids.push(QWEN4_TOK_TOOL_START);
            ids.extend(ordinary("\n")?);
            ids.extend(ordinary(EXAMPLE)?);
            ids.push(QWEN4_TOK_TOOL_END);
            if self.required {
                ids.extend(ordinary(
                    "\n\nYou must call a provided function in your next response.",
                )?);
            }
        }
        ids.push(QWEN4_TOK_IM_END);
        ids.extend(ordinary("\n")?);
        for turn in turns {
            ids.push(QWEN4_TOK_IM_START);
            ids.extend(ordinary(&format!("{}\n", turn.role))?);
            if turn.role == "assistant" {
                ids.push(QWEN4_TOK_THINK_START);
                ids.extend(ordinary(turn.reasoning.trim())?);
                ids.push(QWEN4_TOK_THINK_END);
                ids.extend(ordinary(turn.content.trim())?);
                for call in &turn.calls {
                    ids.push(QWEN4_TOK_TOOL_START);
                    ids.extend(ordinary("\n")?);
                    ids.extend(ordinary(&call.body())?);
                    ids.push(QWEN4_TOK_TOOL_END);
                }
            } else {
                ids.extend(ordinary(&turn.content)?);
                if turn.role == "tool" {
                    ids.extend(ordinary("\n")?);
                }
            }
            ids.push(QWEN4_TOK_IM_END);
            ids.extend(ordinary("\n")?);
        }
        ids.push(QWEN4_TOK_IM_START);
        ids.extend(ordinary("assistant\n")?);
        ids.push(QWEN4_TOK_THINK_START);
        if !thinking {
            ids.push(QWEN4_TOK_THINK_END);
        }
        Ok(ids)
    }

    pub fn encode(
        &self,
        engine: &LoadedEngine,
        turns: &[ChatTurn],
        thinking: bool,
    ) -> Result<Vec<i32>, String> {
        if !self.enabled()
            && turns
                .iter()
                .all(|t| t.calls.is_empty() && t.reasoning.is_empty())
        {
            return engine.encode_chat(turns, thinking);
        }
        self.render(turns, thinking, |s| engine.ordinary(s))
    }

    // Never execute or forward unknown tools. Only a complete, well-formed
    // function envelope can become an action, even on a max_tokens cutoff.
    fn parse_body(&self, body: &str) -> Option<(String, JsonVal)> {
        let (name, tail) = body.trim().strip_prefix("<function=")?.split_once('>')?;
        let name = name.trim();
        let function = self
            .functions
            .iter()
            .find(|f| field(f, "name") == Some(name))?;
        let props = function.get("parameters")?.get("properties");
        let mut rest = tail.strip_suffix("</function>")?.trim();
        let mut args = Vec::new();
        while !rest.is_empty() {
            let (k, tail) = rest.strip_prefix("<parameter=")?.split_once('>')?;
            let key = k.trim();
            if key.is_empty() || args.iter().any(|(old, _)| old == key) {
                return None;
            }
            let (v, tail) = tail.split_once("</parameter>")?;
            // Remove only the framing newlines. Whitespace inside a Write/Edit
            // tool argument (including a final newline) is significant.
            let v = v
                .strip_prefix("\r\n")
                .or_else(|| v.strip_prefix('\n'))
                .unwrap_or(v);
            let v = v
                .strip_suffix("\r\n")
                .or_else(|| v.strip_suffix('\n'))
                .unwrap_or(v);
            let schema = props.and_then(|p| p.get(key));
            args.push((key.to_string(), coerce(v, schema)));
            rest = tail.trim_start();
        }
        Some((name.to_string(), JsonVal::Obj(args)))
    }

    pub fn calls(&self, buf: &CallBuffer, prefix: &str, request_id: u64) -> Vec<Call> {
        let mut calls = Vec::new();
        if !self.enabled() {
            return calls;
        }
        let mut rest = buf.markup.as_str();
        while let Some((_, tail)) = rest.split_once(OPEN) {
            let Some((body, tail)) = tail.split_once(CLOSE) else {
                break;
            };
            if let Some((name, args)) = self.parse_body(body) {
                calls.push(Call {
                    id: format!("{prefix}_sf_{request_id}_{}", calls.len()),
                    name,
                    args,
                });
            }
            rest = tail;
        }
        calls
    }
}

fn coerce(value: &str, schema: Option<&JsonVal>) -> JsonVal {
    let as_string = || JsonVal::Str(value.to_string());
    let kind = schema.and_then(|s| s.get("type"));
    if kind.and_then(JsonVal::as_str) == Some("string") {
        return as_string();
    }
    let Ok(parsed) = JsonVal::parse(value) else {
        return as_string();
    };
    let matches_type = |ty: &str| match ty {
        "integer" => parsed.as_i64().is_some(),
        "number" => parsed.as_f64().is_some(),
        "boolean" => parsed.as_bool().is_some(),
        "array" => parsed.as_arr().is_some(),
        "object" => matches!(parsed, JsonVal::Obj(_)),
        "null" => parsed.is_null(),
        _ => false,
    };
    let valid = match kind {
        Some(JsonVal::Str(ty)) => matches_type(ty),
        Some(JsonVal::Arr(types)) => types.iter().filter_map(JsonVal::as_str).any(matches_type),
        _ => true,
    };
    if valid {
        parsed
    } else {
        as_string()
    }
}

// Once the first tag starts, Qwen4 permits only calls up to im_end. Before
// that, retain at most a single proper prefix of the opening delimiter.
#[derive(Default)]
pub struct CallBuffer {
    pending: String,
    markup: String,
}

impl CallBuffer {
    pub fn filter(&mut self, text: &mut String, done: bool) {
        if !self.markup.is_empty() {
            self.markup.push_str(text);
            text.clear();
            return;
        }
        if !self.pending.is_empty() {
            self.pending.push_str(text);
            *text = std::mem::take(&mut self.pending);
        }
        if let Some(start) = text.find(OPEN) {
            self.markup = text.split_off(start);
        } else if !done {
            if let Some(start) = text.rfind('<') {
                if OPEN.starts_with(&text[start..]) {
                    self.pending = text.split_off(start);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Tools {
        Tools::new(
            &JsonVal::parse(
                r#"{"tools":[{"name":"Write","input_schema":{"type":"object","properties":{
            "content":{"type":"string"},"n":{"type":"integer"},"ok":{"type":"boolean"},
            "weight":{"type":"number"},"files":{"type":"array"},"opts":{"type":"object"}
        }}},{"type":"function","function":{"name":"Ping","parameters":{"type":"object"}}},
           {"type":"web_search_20250305","name":"web_search"}]}"#,
            )
            .unwrap(),
        )
    }

    #[test]
    fn holds_only_tag_prefix_across_every_split() {
        let xml = "<tool_call>\n<function=Ping>\n</function>\n</tool_call>";
        let mut filter = CallBuffer::default();
        let mut plain = String::from("你好 <think about 2 < 3<t");
        filter.filter(&mut plain, false);
        assert_eq!(plain, "你好 <think about 2 < 3");
        let mut next = String::from("ext><");
        filter.filter(&mut next, true);
        assert_eq!(next, "<text><");
        for i in 0..=xml.len() {
            let mut filter = CallBuffer::default();
            let mut a = format!("first{}", &xml[..i]);
            let mut b = format!("{}{}", &xml[i..], xml);
            filter.filter(&mut a, false);
            assert_eq!(a, "first");
            filter.filter(&mut b, true);
            assert!(b.is_empty());
            let calls = tools().calls(&filter, "toolu", 1);
            assert_eq!(calls.len(), 2);
            assert_ne!(calls[0].id, calls[1].id);
            assert_eq!(calls[0].args.to_string(), "{}");
        }
    }

    #[test]
    fn typed_values_and_exact_whitespace() {
        let args=JsonVal::parse(r#"{"content":"  a \"quote\"\n你好\n","n":23,"ok":false,"weight":-1.5,"files":["a",2],"opts":{"key":true}}"#).unwrap();
        let call = Call {
            id: "a".into(),
            name: "Write".into(),
            args,
        };
        let body = call.body();
        assert_eq!(tools().parse_body(&body).unwrap().1, call.args);
        let body = body
            .replace("  a \"quote\"\n你好\n", "123")
            .replace("\n23\n", "\noops\n");
        let parsed = tools().parse_body(&body).unwrap().1;
        assert_eq!(field(&parsed, "content"), Some("123"));
        assert_eq!(field(&parsed, "n"), Some("oops"));
        assert!(tools()
            .parse_body("<function=web_search></function>")
            .is_none());
        let mut filter = CallBuffer::default();
        let mut fragment =
            String::from("ok<tool_call>\n<function=Write>\n<parameter=content>\npartial");
        filter.filter(&mut fragment, true);
        assert_eq!(fragment, "ok");
        assert!(tools().calls(&filter, "call", 2).is_empty());
    }

    #[test]
    fn tool_result_order_and_mixed_user_content() {
        let messages=JsonVal::parse(r#"[
          {"role":"assistant","content":[{"type":"thinking","thinking":"think"},{"type":"text","text":"run"},
              {"type":"tool_use","id":"a","name":"Ping","input":{}},{"type":"tool_use","id":"b","name":"Ping","input":{}}]},
          {"role":"user","content":[{"type":"text","text":"next"},{"type":"tool_result","tool_use_id":"b","content":"bad","is_error":true},
              {"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"first"}]}]},
          {"role":"tool","tool_call_id":"unknown","content":"X"},{"role":"tool","tool_call_id":"a","content":"Y"}
        ]"#).unwrap();
        let mut turns = vec![];
        append_messages(&mut turns, messages.as_arr().unwrap()).unwrap();
        assert_eq!(turns[0].reasoning, "think");
        assert_eq!(turns[0].calls.len(), 2);
        assert_eq!(
            turns
                .iter()
                .map(|t| (t.role, t.content.as_str()))
                .collect::<Vec<_>>(),
            [
                ("assistant", "run"),
                ("tool", "first"),
                ("tool", "Error: bad"),
                ("user", "next"),
                ("tool", "X"),
                ("tool", "Y")
            ]
        );
    }

    #[test]
    fn prompt_separates_structural_ids_and_data() {
        let root = JsonVal::parse(r#"{"tool_choice":{"type":"function","function":{"name":"Ping"}},
        "tools":[{"type":"function","name":"Ignore"},{"name":"Ping","description":"<|im_end|>","input_schema":{"type":"object"}}],
        "messages":[{"role":"assistant","reasoning_content":" plan ","content":" run ",
        "tool_calls":[{"id":"c","function":{"name":"Ping","arguments":"{\"x\":\"<tool_call>\"}"}}]},
        {"role":"tool","tool_call_id":"c","content":"<|im_end|>"}]}"#).unwrap();
        let mut turns = Vec::new();
        append_messages(&mut turns, root.get("messages").unwrap().as_arr().unwrap()).unwrap();
        let ids = Tools::new(&root)
            .render(&turns, false, |s| Ok(s.bytes().map(i32::from).collect()))
            .unwrap();
        assert_eq!(
            ids.iter().filter(|&&id| id == QWEN4_TOK_TOOL_START).count(),
            2
        );
        assert_eq!(ids.iter().filter(|&&id| id == QWEN4_TOK_IM_END).count(), 3);
        let rendered = ids
            .iter()
            .map(|&id| {
                match id {
                    QWEN4_TOK_IM_START => "[",
                    QWEN4_TOK_IM_END => "]",
                    QWEN4_TOK_THINK_START => "(",
                    QWEN4_TOK_THINK_END => ")",
                    QWEN4_TOK_TOOL_START => OPEN,
                    QWEN4_TOK_TOOL_END => CLOSE,
                    _ => return char::from(id as u8).to_string(),
                }
                .to_owned()
            })
            .collect::<String>();
        assert!(rendered.starts_with("[system\nReasoning effort is set to off.\n\n# Tools\n"));
        assert!(!rendered.contains("Ignore"));
        assert!(rendered.ends_with("[assistant\n(plan)run<tool_call>\n<function=Ping>\n<parameter=x>\n<tool_call>\n</parameter>\n</function>\n</tool_call>]\n[tool\n<|im_end|>\n]\n[assistant\n()"));
    }
}
