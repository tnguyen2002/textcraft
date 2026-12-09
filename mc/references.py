"""Reference images for a build request: three web image searches, one picture each, shown to the model that
writes the build.

  queries(prompt)   three image-search queries for a (rewritten) build request, written by the rewriter's model
                    on OpenRouter: the whole subject, a distinctive part or material, and the setting or style
  search(query)     one Tavily search with images on -> candidate image URLs (TAVILY_API_KEY)
  fetch(url)        download one candidate; None unless it is a JPEG, PNG, WebP or GIF of a usable size
  find(prompt)      the three steps together -> [{"query", "url", "media_type", "data" (bytes)}], at most one per query
  blocks(refs)      the Anthropic content blocks that put the pictures before the request text

Only a model that reads images can use them (the teacher). The distilled student was trained on text alone.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor

QUERY_SYSTEM = """You pick reference pictures for someone about to build a described structure or scene in Minecraft. Given the build request, write three web image-search queries, each 3 to 8 words, that would find a clear photo or illustration to build from:
1. the whole subject, as it would look from outside
2. its most distinctive part, material or detail
3. its setting, style or overall composition
Search for the real thing or concept art of it, not for Minecraft builds. Reply with a JSON list of three strings and nothing else."""

NOTE = ("The pictures above are reference images found on the web for this request, one per search ({queries}). "
        "Use them for shape, proportions, materials and detail where they fit the request; the request below is "
        "what to build, and a picture that does not match it should be ignored.")

MEDIA = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG": "image/png", b"GIF8": "image/gif", b"RIFF": "image/webp"}
MAX_BYTES, MIN_BYTES, MIN_EDGE = 4_000_000, 8_000, 200
UA = "Mozilla/5.0 (compatible; reference-image-fetcher)"


def queries(prompt: str, model: str | None = None, client=None) -> tuple[list[str], float]:
    """(three search queries, cost in $); fewer when the model's reply cannot be read."""
    import openai

    from mc.server import IMPROVE_MODEL, load_env_file

    load_env_file()
    client = client or openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                                     max_retries=3, timeout=60)
    r = client.chat.completions.create(
        model=model or IMPROVE_MODEL, max_tokens=2000,
        messages=[{"role": "system", "content": QUERY_SYSTEM}, {"role": "user", "content": f"Build request: {prompt}"}],
        extra_body={"reasoning": {"effort": "low"}, "usage": {"include": True}})
    text = (r.choices[0].message.content if r.choices else "") or ""
    try:
        got = json.loads(text[text.index("["):text.rindex("]") + 1])
    except ValueError:
        got = []
    out = [" ".join(str(q).split())[:120] for q in got if isinstance(q, str) and q.strip()][:3]
    return out, float(getattr(r.usage, "cost", 0.0) or 0.0)


def search(query: str, timeout: float = 20) -> list[dict]:
    """Candidate images for one query, best first: [{"url", "description"}]."""
    from mc.server import load_env_file

    load_env_file()
    body = json.dumps({"query": query, "include_images": True, "include_image_descriptions": True,
                       "search_depth": "basic", "max_results": 5}).encode()
    req = urllib.request.Request("https://api.tavily.com/search", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    out = []
    for im in data.get("images") or []:
        im = {"url": im} if isinstance(im, str) else im
        if str(im.get("url", "")).startswith("http"):
            out.append({"url": im["url"], "description": im.get("description") or ""})
    return out


def image_size(data: bytes, media: str) -> tuple[int, int] | None:
    """(width, height) from the file header, without an imaging library; None when it cannot be read."""
    try:
        if media == "image/png":
            return struct.unpack(">II", data[16:24])
        if media == "image/gif":
            return struct.unpack("<HH", data[6:10])
        if media == "image/webp":
            kind = data[12:16]
            if kind == b"VP8X":
                return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
            if kind == b"VP8 ":
                w, h = struct.unpack("<HH", data[26:30])
                return w & 0x3FFF, h & 0x3FFF
            if kind == b"VP8L":
                b = int.from_bytes(data[21:25], "little")
                return (b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1
            return None
        i = 2  # JPEG: walk the segments to the frame header
        while i + 9 < len(data):
            if data[i] != 0xFF:
                return None
            marker, length = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return w, h
            i += 2 + length
    except (struct.error, IndexError):
        pass
    return None


def fetch(url: str, timeout: float = 10) -> dict | None:
    """{"url", "media_type", "data", "size"} for a usable picture, else None (any failure is just a miss)."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "image/*"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(MAX_BYTES + 1)
    except Exception:  # noqa: BLE001 - a dead link, a refusal, a timeout: try the next candidate
        return None
    media = next((m for magic, m in MEDIA.items() if data.startswith(magic)), None)
    if media == "image/webp" and data[8:12] != b"WEBP":
        media = None
    if media is None or not MIN_BYTES <= len(data) <= MAX_BYTES:
        return None
    size = image_size(data, media)
    if size is None or min(size) < MIN_EDGE or max(size) > 7900 or max(size) / min(size) > 4:
        return None
    return {"url": url, "media_type": media, "data": data, "size": list(size)}


def find_one(query: str, tries: int = 6) -> dict | None:
    try:
        candidates = search(query)
    except Exception:  # noqa: BLE001 - the search failing must not fail the build
        return None
    for c in candidates[:tries]:
        got = fetch(c["url"])
        if got:
            return {"query": query, "description": c["description"], **got}
    return None


def find(prompt: str, model: str | None = None) -> tuple[list[dict], list[str], float]:
    """(pictures, the queries asked, the query writer's cost in $): at most one picture per query, in order."""
    qs, cost = queries(prompt, model)
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(find_one, qs))
    return [g for g in got if g], qs, cost


def blocks(refs: list[dict], text: str) -> list[dict]:
    """The user turn's content for Claude: the pictures, a line saying what they are, then the request text."""
    if not refs:
        return [{"type": "text", "text": text}]
    out = [{"type": "image", "source": {"type": "base64", "media_type": r["media_type"],
                                        "data": base64.standard_b64encode(r["data"]).decode()}} for r in refs]
    note = NOTE.format(queries="; ".join(f'"{r["query"]}"' for r in refs))
    return [*out, {"type": "text", "text": f"{note}\n\n{text}"}]
