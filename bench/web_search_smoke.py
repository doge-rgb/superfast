#!/usr/bin/env python3
"""Live Claude Code WebSearch protocol check. Sends the fixed test query to DDGS."""

import argparse
import json
import re
from urllib.parse import urlsplit

from tool_smoke import post

BASE = "http://127.0.0.1:8004"
QUERY = "黎曼猜想 被证明了吗"
USAGE = dict(input_tokens=0, output_tokens=0, cache_creation_input_tokens=0,
             cache_read_input_tokens=0, server_tool_use={"web_search_requests": 1})


def from_events(events):
    start, tool, args, stop0, result, stop1, text, delta, stop2, end, stop = events
    assert start["type"] == "message_start"
    message = start["message"]
    assert message["content"] == [] and message["stop_reason"] is None
    for index, (block, close) in enumerate(((tool, stop0), (result, stop1), (text, stop2))):
        assert block["type"] == "content_block_start" and block["index"] == index
        assert close == {"type": "content_block_stop", "index": index}
        message["content"].append(block["content_block"])
    assert tool["content_block"]["input"] == {} and text["content_block"]["text"] == ""
    assert args["type"] == delta["type"] == "content_block_delta"
    assert args["index"] == 0 and args["delta"]["type"] == "input_json_delta"
    assert delta["index"] == 2 and delta["delta"]["type"] == "text_delta"
    tool["content_block"]["input"] = json.loads(args["delta"]["partial_json"])
    text["content_block"]["text"] = delta["delta"]["text"]
    assert end["type"] == "message_delta" and end["usage"] == USAGE
    assert end["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}
    assert stop == {"type": "message_stop"}
    message.update(end["delta"])
    return message


def check(base, stream):
    response = post(base, "messages", model="claude-sonnet", max_tokens=1024, stream=stream,
                    tools=[{"type": "web_search_20250305", "name": "web_search"}],
                    messages=[{"role": "user", "content": "Perform a web search for the query: " + QUERY}])
    message = from_events(response) if stream else response
    assert message["type"] == "message" and message["role"] == "assistant"
    assert message["model"] == "claude-sonnet" and message["usage"] == USAGE
    assert message["stop_reason"] == "end_turn" and message["stop_sequence"] is None
    tool, result, text = message["content"]
    assert re.fullmatch("srvtoolu_[0-9a-f]+", tool["id"])
    assert tool["type"] == "server_tool_use" and tool["name"] == "web_search"
    assert tool["input"] == {"query": QUERY}
    assert result["type"] == "web_search_tool_result" and result["tool_use_id"] == tool["id"]
    rows = result["content"]
    assert isinstance(rows, list) and 0 < len(rows) <= 5, result
    assert text["type"] == "text"
    urls = []
    for row in rows:
        assert row["type"] == "web_search_result" and row["encrypted_content"] == ""
        assert row["title"] and row["page_age"] is None
        url = urlsplit(row["url"])
        assert url.scheme in ("https", "http") and url.hostname and url.username is None
        assert f'{row["title"]}\n{row["url"]}\n' in text["text"]
        urls.append(row["url"])
    assert any(url.startswith("https://") for url in urls)
    print("SSE" if stream else "JSON", len(urls), "results", *urls, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE)
    args = parser.parse_args()
    for stream in (False, True):
        check(args.base_url.rstrip("/").removesuffix("/v1"), stream)
