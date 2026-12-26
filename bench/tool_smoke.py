#!/usr/bin/env python3
"""Exercise native Qwen4 tools on a running server. Never execute generated commands."""

import argparse
import json
import urllib.request


def post(base, path, **body):
    req = urllib.request.Request(base + "/v1/" + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=120) as response:
        if not body.get("stream"):
            return json.load(response)
        assert response.headers.get_content_type() == "text/event-stream"
        events = []
        event = None
        for line in response:
            if line.startswith(b"event:"):
                event = line[6:].decode().strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                assert path == "chat/completions"
                return events
            item = json.loads(data)
            assert "error" not in item, item
            if path == "messages":
                assert event == item["type"], item
                event = None
            events.append(item)
        assert path == "messages", "missing [DONE]"
        return events


def clean(text):
    for tag in ("<tool_call", "</tool_call", "<function=", "<parameter="):
        assert tag not in text, text
    return text.strip()


def schema(key):
    return {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]}


def anthropic(base, model):
    messages = [{"role": "user", "content": "请调用 Bash 工具运行 pwd 查看当前目录"}]
    tool = {"name": "Bash", "description": "Run a shell command.", "input_schema": schema("command")}
    body = dict(model=model, messages=messages, tools=[tool])
    plain = post(base, "messages/count_tokens", **dict(body, tools=[]))["input_tokens"]
    for stop in ("tool_use", "end_turn"):
        count = post(base, "messages/count_tokens", **body)["input_tokens"]
        assert count > plain > 0, (count, plain)
        events = post(base, "messages", **body, stream=True, temperature=0, max_tokens=256)
        assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
        usage = events[0]["message"]["usage"]
        assert count == usage["input_tokens"] + usage.get("cache_read_input_tokens", 0), usage
        assert events[-2]["type"] == "message_delta" and events[-2]["delta"]["stop_reason"] == stop, events
        blocks, block = [], None
        for e in events[1:-2]:
            if e["type"] == "ping":
                continue
            assert e["index"] == len(blocks), e
            if e["type"] == "content_block_start":
                assert block is None
                block, parts = e["content_block"], []
                if block["type"] == "tool_use":
                    assert block["input"] == {}
            elif e["type"] == "content_block_delta":
                d = e["delta"]
                kind = block["type"]
                assert d["type"] == ("input_json_delta" if kind == "tool_use" else kind + "_delta")
                parts.append(d["partial_json" if kind == "tool_use" else kind])
            else:
                assert e["type"] == "content_block_stop" and block is not None
                if block["type"] == "tool_use":
                    block["input"] = json.loads("".join(parts))
                else:
                    block[block["type"]] += "".join(parts)
                blocks.append(block)
                block = None
        assert block is None
        text = clean("".join(b.get("text", "") for b in blocks))
        calls = [b for b in blocks if b["type"] == "tool_use"]
        if stop == "tool_use":
            assert len(calls) == 1, blocks
            call = calls[0]
            assert call["id"].startswith("toolu_sf_") and call["name"] == "Bash", call
            assert call["input"] == {"command": "pwd"}, call
            cwd = "/workspace/superfast"
            result = {"type": "tool_result", "tool_use_id": call["id"], "content": cwd}
            messages.extend([{"role": "assistant", "content": blocks}, {"role": "user", "content": [result]}])
            print(f"Anthropic SSE  tool_use {call} ({count} tokens vs {plain} without tools)")
        else:
            assert not calls and cwd in text, blocks
            print(f"               end_turn {text}")


READ = {"name": "read_file", "description": "Read a file by its exact path.", "parameters": schema("path")}
QUERY = "Call read_file once with path /tmp/check.txt and tell me the exact contents returned by the tool."


def chat(base, model):
    messages = [{"role": "user", "content": QUERY}]
    tool = {"type": "function", "function": READ}
    for stop in ("tool_calls", "stop"):
        events = post(base, "chat/completions", model=model, messages=messages, tools=[tool],
                      temperature=0, max_tokens=256, stream=True, stream_options={"include_usage": True})
        choices = [c for e in events for c in e["choices"]]
        assert choices[-1]["finish_reason"] == stop and all(c["finish_reason"] is None for c in choices[:-1]), choices
        deltas = [c["delta"] for c in choices]
        text = clean("".join(d.get("content") or "" for d in deltas))
        calls = [c for d in deltas for c in d.get("tool_calls", [])]
        if stop == "tool_calls":
            assert calls and all(c["index"] == 0 for c in calls), calls
            first = calls[0]
            assert first["id"].startswith("call_sf_") and first["type"] == "function", first
            assert first["function"]["name"] == "read_file", first
            args = "".join(c["function"].get("arguments", "") for c in calls)
            assert json.loads(args) == {"path": "/tmp/check.txt"}, args
            call = {"id": first["id"], "type": "function", "function": {"name": "read_file", "arguments": args}}
            messages.append({"role": "assistant", "content": text or None, "tool_calls": [call]})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": "jade-7351"})
            print(f"Chat SSE       tool_calls {call}")
        else:
            assert not calls and "jade-7351" in text, choices
            print(f"               stop {text}")


def responses(base, model):
    body = dict(model=model, tools=[dict(type="function", **READ)], temperature=0, max_output_tokens=256)
    first = post(base, "responses", **body, input=QUERY + " Prefix your final answer with CHECK42.")
    assert first["status"] == "completed" and first["id"], first
    clean(json.dumps(first["output"]))
    calls = [item for item in first["output"] if item["type"] == "function_call"]
    assert len(calls) == 1, first
    call = calls[0]
    assert call["call_id"] and call["name"] == "read_file", call
    assert json.loads(call["arguments"]) == {"path": "/tmp/check.txt"}, call
    result = {"type": "function_call_output", "call_id": call["call_id"], "output": "amber-8296"}
    final = post(base, "responses", **body, previous_response_id=first["id"], input=[result])
    assert final["status"] == "completed" and all(i["type"] != "function_call" for i in final["output"]), final
    text = clean("".join(p["text"] for i in final["output"] for p in i.get("content", []) if p["type"] == "output_text"))
    assert "CHECK42" in text and "amber-8296" in text, final
    print(f"Responses JSON function_call {call}\n               completed {text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8004")
    parser.add_argument("--model", default="qwen4-35b-a3b-superfast-4bit")
    args = parser.parse_args()
    for test in (anthropic, chat, responses):
        test(args.base_url.rstrip("/").removesuffix("/v1"), args.model)
    print("TOOL SMOKE OK")
