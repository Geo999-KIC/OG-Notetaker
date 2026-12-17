"""Standalone instant Notion sync for local Markdown meeting notes + screenshots.

Uses the official Notion REST API (Notion-Version: 2022-06-28) including
Notion's Direct File Upload API (/v1/file_uploads) so local meeting screenshots
are uploaded and embedded natively inside each synced Notion page.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import mimetypes
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2 as httpx

from .config import AppConfig, DEFAULT_CONFIG, write_json_atomic

NOTION_API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
MAX_RICH_TEXT_LEN = 1850
MAX_BLOCKS_PER_CALL = 95

_INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*|\[[^\]]+\]\([^)]+\))"
)
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")


@dataclass(frozen=True)
class NotionSyncResult:
    page_id: str
    url: str
    uploaded_images: int


def _normalize_notion_id(raw: str) -> str:
    """Accept a raw UUID, compact 32-char ID, or full Notion URL and return clean UUID."""
    text = raw.strip()
    m = re.search(r"([0-9a-fA-F]{32}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", text)
    if not m:
        return text
    hex_id = m.group(1).replace("-", "").lower()
    return f"{hex_id[:8]}-{hex_id[8:12]}-{hex_id[12:16]}-{hex_id[16:20]}-{hex_id[20:]}"


def _notion_headers(api_key: str, json_body: bool = True) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Notion-Version": NOTION_VERSION,
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def _parse_frontmatter(md_text: str) -> tuple[dict[str, str], str]:
    lines = md_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, md_text
    meta: dict[str, str] = {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
        if ":" in lines[idx]:
            k, v = lines[idx].split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    if end_idx is None:
        return {}, md_text
    return meta, "\n".join(lines[end_idx + 1 :]).lstrip("\n")


def _chunk_text(text: str, limit: int = MAX_RICH_TEXT_LEN) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, limit)
        if split_at <= limit // 2:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:]
    return chunks


def _parse_inline_rich_text(text: str) -> list[dict[str, Any]]:
    """Convert basic Markdown inline formatting (**bold**, *italic*, `code`, [a](url)) to Notion rich_text."""
    rich: list[dict[str, Any]] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            plain = text[pos : match.start()]
            for part in _chunk_text(plain):
                rich.append({"type": "text", "text": {"content": part}})
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            inner = token[2:-2]
            for part in _chunk_text(inner):
                rich.append(
                    {
                        "type": "text",
                        "text": {"content": part},
                        "annotations": {"bold": True},
                    }
                )
        elif token.startswith("`") and token.endswith("`"):
            inner = token[1:-1]
            for part in _chunk_text(inner):
                rich.append(
                    {
                        "type": "text",
                        "text": {"content": part},
                        "annotations": {"code": True},
                    }
                )
        elif token.startswith("*") and token.endswith("*"):
            inner = token[1:-1]
            for part in _chunk_text(inner):
                rich.append(
                    {
                        "type": "text",
                        "text": {"content": part},
                        "annotations": {"italic": True},
                    }
                )
        elif token.startswith("["):
            lm = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", token)
            if lm:
                label, url = lm.group(1), lm.group(2)
                if url.startswith(("http://", "https://")):
                    rich.append(
                        {
                            "type": "text",
                            "text": {"content": label[:MAX_RICH_TEXT_LEN], "link": {"url": url}},
                        }
                    )
                else:
                    rich.append({"type": "text", "text": {"content": label[:MAX_RICH_TEXT_LEN]}})
        pos = match.end()

    if pos < len(text):
        for part in _chunk_text(text[pos:]):
            rich.append({"type": "text", "text": {"content": part}})

    return rich or [{"type": "text", "text": {"content": ""}}]


def _request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    retries: int = 2,
    rate_limit_only: bool = False,
    **kwargs: Any,
) -> httpx.Response:
    """For page creation and appends only retry explicit rate-limit rejections."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.request(method, url, **kwargs)
            retryable = resp.status_code == 429 or (
                not rate_limit_only and resp.status_code in (500, 502, 503, 504)
            )
            if retryable and attempt < retries:
                retry_after = float(resp.headers.get("retry-after", "1.5") or "1.5")
                time.sleep(min(retry_after, 5.0))
                continue
            return resp
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_exc = exc
            if not rate_limit_only and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise last_exc or RuntimeError(f"Notion request failed: {method} {url}")


def _upload_image_to_notion(
    image_path: Path,
    api_key: str,
    client: httpx.Client | None = None,
) -> str:
    """Upload a local image via Notion's Direct File Upload API and return its file_upload ID."""
    mime_type, _ = mimetypes.guess_type(str(image_path))
    mime_type = mime_type or "image/jpeg"
    own_client = client is None
    http_client = client or httpx.Client()
    try:
        create_resp = _request_with_retry(
            http_client,
            "POST",
            f"{NOTION_API_BASE}/file_uploads",
            headers=_notion_headers(api_key, json_body=True),
            json={
                "mode": "single_part",
                "filename": image_path.name,
                "content_type": mime_type,
            },
            timeout=30.0,
        )
        if create_resp.status_code >= 400:
            raise RuntimeError(
                f"Notion file_uploads create failed ({create_resp.status_code}): {create_resp.text[:300]}"
            )
        upload_id = str(create_resp.json()["id"])

        send_resp = _request_with_retry(
            http_client,
            "POST",
            f"{NOTION_API_BASE}/file_uploads/{upload_id}/send",
            headers=_notion_headers(api_key, json_body=False),
            files={"file": (image_path.name, image_path.read_bytes(), mime_type)},
            timeout=60.0,
        )
        if send_resp.status_code >= 400:
            raise RuntimeError(
                f"Notion file_uploads send failed ({send_resp.status_code}): {send_resp.text[:300]}"
            )
        return upload_id
    finally:
        if own_client:
            http_client.close()


def _upload_images_parallel(
    image_paths: list[Path],
    api_key: str,
    client: httpx.Client,
    max_workers: int = 4,
) -> dict[Path, str]:
    """Upload multiple local screenshots concurrently while reusing pooled connections."""
    unique_paths = list(dict.fromkeys(p for p in image_paths if p.exists() and p.is_file()))
    if not unique_paths:
        return {}
    uploaded_map: dict[Path, str] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_paths))) as pool:
        future_map = {
            pool.submit(_upload_image_to_notion, path, api_key, client): path
            for path in unique_paths
        }
        for fut in as_completed(future_map):
            path = future_map[fut]
            try:
                uploaded_map[path] = fut.result()
            except Exception as exc:
                raise RuntimeError(f"Notion image upload failed for {path.name}: {exc}") from exc
    return uploaded_map


def _format_duration_short(seconds_str: str) -> str:
    try:
        total = int(round(float(seconds_str)))
    except (ValueError, TypeError):
        return ""
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _map_platform_select(raw: str) -> str:
    low = (raw or "").strip().lower()
    if "team" in low:
        return "Microsoft Teams"
    if "meet" in low or "google" in low:
        return "Google Meet"
    return "Other"


def build_notion_blocks_from_markdown(
    note_path: Path,
    api_key: str | None = None,
    upload_images: bool = True,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Parse a local meeting Markdown note into metadata + Notion block objects.

    Pre-uploads referenced local images concurrently for ~4x faster sync.
    Returns (extracted_summary_meta, blocks, uploaded_image_count).
    """
    raw_text = note_path.read_text(encoding="utf-8")
    fm, body = _parse_frontmatter(raw_text)
    lines = body.splitlines()

    # Pre-scan local image paths and upload in parallel before building blocks
    uploaded_map: dict[Path, str] = {}
    if upload_images and api_key:
        to_upload: list[Path] = []
        fenced = False
        for raw_line in lines:
            if raw_line.strip().startswith("```"):
                fenced = not fenced
            m = _IMAGE_RE.match(raw_line.strip())
            if m and not fenced:
                resolved = (note_path.parent / m.group(2).strip()).resolve()
                if not resolved.is_file():
                    raise FileNotFoundError(f"Referenced image missing: {resolved.name}")
                to_upload.append(resolved)
        if to_upload:
            if client is not None:
                uploaded_map = _upload_images_parallel(to_upload, api_key, client)
            else:
                with httpx.Client() as tmp_client:
                    uploaded_map = _upload_images_parallel(to_upload, api_key, tmp_client)

    blocks: list[dict[str, Any]] = []
    uploaded_images = 0
    participants_list: list[str] = []
    action_items_count = 0

    current_section = ""
    in_details = False
    in_code_block = False
    code_lines: list[str] = []
    title_from_h1 = fm.get("title", "")

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Track fenced code blocks (especially Full Transcript inside <details>)
        if stripped.startswith("```"):
            if not in_code_block:
                in_code_block = True
                code_lines = []
            else:
                in_code_block = False
                full_code = "\n".join(code_lines).strip()
                if full_code:
                    code_blocks = [
                        {
                            "object": "block",
                            "type": "code",
                            "code": {
                                "rich_text": [{"type": "text", "text": {"content": chunk}}],
                                "language": "plain text",
                            },
                        }
                        for chunk in _chunk_text(full_code)
                    ]
                    if in_details or "transcript" in current_section:
                        title = "Partial Transcript" if "partial" in current_section else "Full Speaker-Attributed Transcript"
                        for offset in range(0, len(code_blocks), 35):
                            label = title
                            if len(code_blocks) > 35:
                                label += f" · Part {offset // 35 + 1}"
                            blocks.append({
                                "object": "block", "type": "toggle",
                                "toggle": {
                                    "rich_text": _parse_inline_rich_text(f"**{label}**"),
                                    "children": code_blocks[offset:offset + 35],
                                },
                            })
                    else:
                        blocks.extend(code_blocks)
            i += 1
            continue

        if in_code_block:
            code_lines.append(line)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        if stripped.lower().startswith("<details"):
            in_details = True
            i += 1
            continue
        if stripped.lower().startswith("</details"):
            in_details = False
            i += 1
            continue
        if stripped.lower().startswith("<summary"):
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            if not title_from_h1:
                title_from_h1 = stripped[2:].strip()
            i += 1
            continue
        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            current_section = heading.lower()
            if "transcript" not in current_section:
                blocks.append(
                    {
                        "object": "block",
                        "type": "heading_2",
                        "heading_2": {"rich_text": _parse_inline_rich_text(heading)},
                    }
                )
            i += 1
            continue
        if stripped.startswith("### "):
            heading = stripped[4:].strip()
            blocks.append(
                {
                    "object": "block",
                    "type": "heading_3",
                    "heading_3": {"rich_text": _parse_inline_rich_text(heading)},
                }
            )
            i += 1
            continue

        # Embedded local image ![caption](path)
        img_match = _IMAGE_RE.match(stripped)
        if img_match:
            caption = img_match.group(1).strip()
            rel_path = img_match.group(2).strip()
            resolved = (note_path.parent / rel_path).resolve()
            upload_id = uploaded_map.get(resolved)
            if upload_id:
                uploaded_images += 1
                img_obj: dict[str, Any] = {
                    "type": "file_upload",
                    "file_upload": {"id": upload_id},
                }
                if caption:
                    img_obj["caption"] = _parse_inline_rich_text(caption)
                blocks.append({"object": "block", "type": "image", "image": img_obj})
            i += 1
            continue

        if stripped.startswith("> **Source**"):
            sources = []
            while i < len(lines) and lines[i].strip().startswith("> **Source**"):
                excerpt = lines[i].strip().removeprefix("> **Source**").lstrip(" ·")
                sources.append({
                    "object": "block", "type": "quote",
                    "quote": {"rich_text": _parse_inline_rich_text(excerpt)},
                })
                i += 1
            for offset in range(0, len(sources), 35):
                blocks.append({
                    "object": "block", "type": "toggle",
                    "toggle": {
                        "rich_text": _parse_inline_rich_text("Transcript evidence"),
                        "children": sources[offset:offset + 35],
                    },
                })
            continue

        if stripped.startswith("> **Needs review**") or (
            current_section == "risks & dependencies" and stripped.startswith("- ")
        ):
            blocks.append({
                "object": "block", "type": "callout",
                "callout": {
                    "rich_text": _parse_inline_rich_text(stripped[2:]),
                    "icon": {"type": "emoji", "emoji": "⚠️"},
                    "color": "yellow_background",
                },
            })
            i += 1
            continue

        # Blockquote (> **On screen:** ...)
        if stripped.startswith("> "):
            quote_text = stripped[2:].strip()
            blocks.append(
                {
                    "object": "block",
                    "type": "quote",
                    "quote": {
                        "rich_text": _parse_inline_rich_text(quote_text),
                        "color": "gray_background",
                    },
                }
            )
            i += 1
            continue

        # Todo checkbox (- [ ] or - [x])
        if stripped.startswith(("- [ ] ", "- [x] ", "- [X] ")):
            checked = stripped[3].lower() == "x"
            item_text = stripped[6:].strip()
            action_items_count += 1
            blocks.append(
                {
                    "object": "block",
                    "type": "to_do",
                    "to_do": {
                        "rich_text": _parse_inline_rich_text(item_text),
                        "checked": checked,
                    },
                }
            )
            i += 1
            continue

        # Bullet list item
        if stripped.startswith("- "):
            bullet_text = stripped[2:].strip()
            if "participant" in current_section:
                pm = re.match(r"^\*\*([^*]+)\*\*", bullet_text)
                if pm:
                    participants_list.append(pm.group(1).strip())
            blocks.append(
                {
                    "object": "block",
                    "type": "bulleted_list_item",
                    "bulleted_list_item": {"rich_text": _parse_inline_rich_text(bullet_text)},
                }
            )
            i += 1
            continue

        # Executive Summary -> highlighted callout block
        if "executive summary" in current_section:
            blocks.append(
                {
                    "object": "block",
                    "type": "callout",
                    "callout": {
                        "rich_text": _parse_inline_rich_text(stripped),
                        "icon": {"type": "emoji", "emoji": "📋"},
                        "color": "blue_background",
                    },
                }
            )
            i += 1
            continue

        # Default paragraph
        blocks.append(
            {
                "object": "block",
                "type": "paragraph",
                "paragraph": {"rich_text": _parse_inline_rich_text(stripped)},
            }
        )
        i += 1

    if any(line.strip() == "## Discussion Chapters" for line in lines):
        blocks.insert(0, {
            "object": "block", "type": "table_of_contents", "table_of_contents": {"color": "gray"}
        })

    extracted_meta = {
        "title": title_from_h1 or note_path.stem,
        "date": fm.get("date", ""),
        "platform": _map_platform_select(fm.get("platform", "")),
        "duration": _format_duration_short(fm.get("duration_seconds", "")),
        "participants": ", ".join(participants_list),
        "action_items_count": action_items_count,
    }
    return extracted_meta, blocks, uploaded_images


def _build_database_properties(
    db_schema: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Match extracted meeting metadata safely against actual Notion database columns."""
    props: dict[str, Any] = {}
    title_text = str(meta.get("title") or "Meeting Note")

    # Find the database's title column dynamically (usually "Meeting" or "Name")
    title_prop_name = None
    for prop_name, prop_def in db_schema.items():
        if prop_def.get("type") == "title":
            title_prop_name = prop_name
            break
    if not title_prop_name:
        title_prop_name = "Name"

    props[title_prop_name] = {
        "title": [{"type": "text", "text": {"content": title_text[:200]}}]
    }

    for prop_name, prop_def in db_schema.items():
        ptype = prop_def.get("type")
        low = prop_name.lower()
        if ptype == "date" and meta.get("date") and "date" in low:
            props[prop_name] = {"date": {"start": str(meta["date"])}}
        elif ptype == "select" and meta.get("platform") and "platform" in low:
            props[prop_name] = {"select": {"name": str(meta["platform"])}}
        elif ptype == "rich_text" and meta.get("duration") and "duration" in low:
            props[prop_name] = {
                "rich_text": [{"type": "text", "text": {"content": str(meta["duration"])}}]
            }
        elif ptype == "rich_text" and meta.get("participants") and "participant" in low:
            props[prop_name] = {
                "rich_text": [
                    {"type": "text", "text": {"content": str(meta["participants"])[:1800]}}
                ]
            }
        elif ptype == "number" and "action" in low:
            props[prop_name] = {"number": int(meta.get("action_items_count", 0))}

    return props


def _record_notion_url_in_frontmatter(note_path: Path, notion_url: str) -> None:
    try:
        text = note_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if not lines or lines[0].strip() != "---":
            return
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                # Avoid duplicate line if re-synced
                filtered = [l for l in lines[:idx] if not l.startswith("notion_url:")]
                filtered.append(f"notion_url: {notion_url}")
                new_text = "\n".join(filtered + lines[idx:]) + "\n"
                note_path.write_text(new_text, encoding="utf-8")
                return
    except Exception:
        logging.debug("Could not write notion_url to frontmatter", exc_info=True)


def check_notion_connection(config: AppConfig = DEFAULT_CONFIG) -> tuple[bool, str]:
    """Verify NOTION_API_KEY and access to the configured Meeting Notes database/page."""
    api_key = config.get_notion_api_key()
    if not api_key:
        return (
            False,
            f"NOTION_API_KEY is not set yet in {config.env_file}. "
            "Create a token at https://www.notion.so/my-integrations.",
        )

    me_resp = httpx.get(
        f"{NOTION_API_BASE}/users/me",
        headers=_notion_headers(api_key, json_body=False),
        timeout=15.0,
    )
    if me_resp.status_code >= 400:
        return False, f"Invalid NOTION_API_KEY (HTTP {me_resp.status_code}): {me_resp.text[:200]}"
    bot_name = me_resp.json().get("name") or "Notion Integration"

    db_id = config.get_notion_database_id()
    page_id = config.get_notion_parent_page_id()
    if not db_id and not page_id:
        return (
            False,
            f"Token OK ({bot_name}), but neither NOTION_DATABASE_ID nor NOTION_PARENT_PAGE_ID is set in .env.",
        )

    if db_id:
        clean_id = _normalize_notion_id(db_id)
        resp = httpx.get(
            f"{NOTION_API_BASE}/databases/{clean_id}",
            headers=_notion_headers(api_key, json_body=False),
            timeout=15.0,
        )
        if resp.status_code == 404:
            return (
                False,
                f"Token OK ({bot_name}), but your integration does not have access to the 'Meeting Notes' "
                "database yet! Open the database in Notion -> click '...' (top right) -> Connections -> add your integration.",
            )
        if resp.status_code >= 400:
            return False, f"Database check failed (HTTP {resp.status_code}): {resp.text[:200]}"
        db_title = "".join(t.get("plain_text", "") for t in resp.json().get("title", [])) or "Meeting Notes"
        return True, f"Notion auto-sync is READY! ({bot_name} -> Database '{db_title}')"

    clean_page = _normalize_notion_id(page_id or "")
    resp = httpx.get(
        f"{NOTION_API_BASE}/pages/{clean_page}",
        headers=_notion_headers(api_key, json_body=False),
        timeout=15.0,
    )
    if resp.status_code == 404:
        return (
            False,
            f"Token OK ({bot_name}), but your integration is not connected to page {clean_page}. "
            "Open that page in Notion -> '...' -> Connections -> add your integration.",
        )
    if resp.status_code >= 400:
        return False, f"Parent page check failed (HTTP {resp.status_code}): {resp.text[:200]}"
    return True, f"Notion auto-sync is READY! ({bot_name} -> Parent page {clean_page})"


def _block_batches(blocks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Bound both serialized payload and nested block count on long transcripts."""
    batches = [[]]
    size = 0
    count = 0
    for block in blocks:
        weight = len(json.dumps(block).encode("utf-8"))
        children = len(block[block["type"]].get("children", []))
        if batches[-1] and (len(batches[-1]) >= MAX_BLOCKS_PER_CALL
                            or size + weight > 420000 or count + children + 1 > 900):
            batches.append([])
            count = size = 0
        batches[-1].append(block)
        size += weight
        count += 1 + children
    return batches


def sync_markdown_note_to_notion(
    note_path: Path,
    config: AppConfig = DEFAULT_CONFIG,
) -> NotionSyncResult:
    """Create a rich Notion page (with uploaded local screenshots) from a Markdown note."""
    api_key = config.get_notion_api_key()
    if not api_key:
        raise ValueError("NOTION_API_KEY is not configured in .env.")

    db_id = config.get_notion_database_id()
    parent_page_id = config.get_notion_parent_page_id()
    if not db_id and not parent_page_id:
        raise ValueError("Set NOTION_DATABASE_ID or NOTION_PARENT_PAGE_ID in .env.")

    # Keep acknowledged writes across retries, including a failure after page creation.
    fm, body = _parse_frontmatter(note_path.read_text(encoding="utf-8"))
    local_url = fm.pop("notion_url", None)
    fm.pop("generated_at", None)
    identity = json.dumps([db_id, parent_page_id, fm, body.rstrip()], sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    checkpoint = note_path.with_suffix(".notion.json")
    state = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}
    if state.get("digest") != digest:
        state = {}
    if state.get("complete"):
        if state["url"] and local_url != state["url"]:
            _record_notion_url_in_frontmatter(note_path, state["url"])
        return NotionSyncResult(state["page_id"], state["url"], state["images"])

    with httpx.Client() as client:
        meta, blocks, uploaded_images = build_notion_blocks_from_markdown(
            note_path, api_key=api_key, upload_images=True, client=client
        )

        if db_id:
            clean_db = _normalize_notion_id(db_id)
            db_resp = _request_with_retry(
                client,
                "GET",
                f"{NOTION_API_BASE}/databases/{clean_db}",
                headers=_notion_headers(api_key, json_body=False),
                timeout=20.0,
            )
            if db_resp.status_code == 404:
                raise RuntimeError(
                    "Notion integration is not connected to the Meeting Notes database yet "
                    "(open the database -> '...' -> Connections -> add your integration)."
                )
            if db_resp.status_code >= 400:
                raise RuntimeError(
                    f"Notion database lookup failed ({db_resp.status_code}): {db_resp.text[:300]}"
                )
            db_schema = db_resp.json().get("properties", {})
            parent_obj = {"database_id": clean_db}
            properties_obj = _build_database_properties(db_schema, meta)
        else:
            clean_page = _normalize_notion_id(parent_page_id or "")
            parent_obj = {"page_id": clean_page}
            properties_obj = {
                "title": {
                    "title": [{"type": "text", "text": {"content": str(meta["title"])[:200]}}]
                }
            }

        batches = _block_batches(blocks)
        if not state:
            resp = _request_with_retry(
                client, "POST", f"{NOTION_API_BASE}/pages", rate_limit_only=True,
                headers=_notion_headers(api_key),
                json={
                    "parent": parent_obj,
                    "icon": {"type": "emoji", "emoji": "📝"},
                    "properties": properties_obj,
                    "children": batches[0],
                },
                timeout=45.0,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Notion page creation failed ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            state = {
                "digest": digest, "page_id": str(data["id"]), "url": str(data.get("url") or ""),
                "next_batch": 1, "images": uploaded_images,
            }
            write_json_atomic(checkpoint, state)

        page_id, url = state["page_id"], state["url"]
        for index in range(state["next_batch"], len(batches)):
            response = _request_with_retry(
                client, "PATCH", f"{NOTION_API_BASE}/blocks/{page_id}/children", rate_limit_only=True,
                headers=_notion_headers(api_key), json={"children": batches[index]}, timeout=45.0,
            )
            if response.status_code >= 400:
                raise RuntimeError(
                    f"Notion page incomplete ({response.status_code}). Retry sync to resume at batch {index + 1}."
                )
            state["next_batch"] = index + 1
            write_json_atomic(checkpoint, state)

    if url:
        _record_notion_url_in_frontmatter(note_path, url)
    state["complete"] = True
    write_json_atomic(checkpoint, state)
    print(f"Synced to Notion ({uploaded_images} screenshot(s)): {url}")
    return NotionSyncResult(page_id=page_id, url=url, uploaded_images=uploaded_images)
