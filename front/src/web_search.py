"""Isolated DDGS adapter embedded in superfast-serve. Only search parameters arrive on stdin."""

import json
import signal
import sys
import time
from urllib.parse import urlsplit


def domain_rules(domains):
    rules = []
    for domain in domains or []:
        host, _, path = domain.strip().lower().partition("/")
        rules.append((host, "/" + path if path else ""))
    return rules


def matches(parts, rules):
    host = parts.hostname
    return any(
        (host == name or host.endswith("." + name)) and parts.path.startswith(path)
        for name, path in rules
    )


def sanitize(row):
    url = row.get("href") or row.get("url")
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or len(url) > 2048 or any(c.isspace() or ord(c) < 32 for c in url):
        return None
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("https", "http") or not parts.hostname:
            return None
        if parts.username is not None or parts.password is not None or "\\" in parts.netloc:
            return None
    except ValueError:
        return None
    return {
        "title": str(row.get("title") or "").strip()[:160] or parts.hostname,
        "url": url,
        "snippet": str(row.get("body") or row.get("snippet") or "").strip()[:500],
    }


def clean_rows(rows):
    return [r for row in rows if isinstance(row, dict) and (r := sanitize(row))]


def search(query, allowed_domains=None, blocked_domains=None, max_results=5):
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    allowed = domain_rules(allowed_domains)
    blocked = domain_rules(blocked_domains)
    search_query = query[:300]
    if len(allowed) == 1:
        search_query += " site:" + allowed[0][0]
    # Auto sometimes returns only relative redirects or times out. Try a
    # backend with absolute links before applying the user's domain filters.
    try:
        rows = DDGS(timeout=15).text(search_query, max_results=max_results)
    except DDGSException:
        rows = []
    results = clean_rows(rows)
    for delay in (0, 1):
        if results:
            break
        if delay:
            time.sleep(delay)
        try:
            rows = DDGS(timeout=15).text(search_query, max_results=max_results, backend="yahoo")
        except DDGSException as exc:
            # A transient empty page also surfaces as "No results found".
            if "No results found" not in str(exc):
                raise
            continue
        results = clean_rows(rows)
    filtered = []
    for result in results:
        parts = urlsplit(result["url"])
        if not matches(parts, blocked) and (not allowed or matches(parts, allowed)):
            filtered.append(result)
    return filtered[:max_results]


if __name__ == "__main__":
    # Bound the whole worker too, including DDGS retries and thread shutdown.
    signal.alarm(30)
    params = json.load(sys.stdin.buffer)
    try:
        results = search(**params)
    except ImportError:
        sys.exit(78)
    print(json.dumps(results))
