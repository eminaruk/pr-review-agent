"""PR Review Agent.

Fetches a GitHub PR, triages which files to read carefully, generates a
per-file review with an LLM hosted on io.net Intelligence API, then
synthesizes a final markdown review. Optionally posts the review back
to the PR as an issue comment.

`run(pr_url, post)` is a generator that yields fine-grained progress
events — including streamed LLM token deltas — so the UI can show the
agent thinking in real time, not just step labels.
"""

import json
import os
import re
import time

import requests
from openai import OpenAI

IO_BASE_URL = os.getenv("IO_BASE_URL", "https://api.intelligence.io.solutions/api/v1")
IO_API_KEY = os.getenv("IO_API_KEY")
IO_MODEL = os.getenv("IO_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

MAX_FILES_REVIEWED = 8
MAX_PATCH_CHARS = 6000
PROMPT_PREVIEW_CHARS = 600

SKIP_PATTERNS = [
    r"package-lock\.json$",
    r"yarn\.lock$",
    r"pnpm-lock\.yaml$",
    r"poetry\.lock$",
    r"\.min\.(js|css)$",
    r"^dist/",
    r"^build/",
    r"node_modules/",
    r"\.(png|jpe?g|gif|svg|ico|pdf|zip|tar|gz|woff2?|ttf|mp4|mov|webp)$",
]


def _llm():
    if not IO_API_KEY:
        raise RuntimeError("IO_API_KEY is not set")
    return OpenAI(base_url=IO_BASE_URL, api_key=IO_API_KEY)


def chat(messages, **kwargs):
    """Non-streaming chat. Used for short, structured calls (triage JSON)."""
    kwargs.setdefault("temperature", 0.3)
    resp = _llm().chat.completions.create(model=IO_MODEL, messages=messages, **kwargs)
    return resp.choices[0].message.content


def chat_stream(messages, **kwargs):
    """Streaming chat. Yields ('chunk', delta) tuples then ('done', full_text)."""
    kwargs.setdefault("temperature", 0.3)
    stream = _llm().chat.completions.create(
        model=IO_MODEL, messages=messages, stream=True, **kwargs
    )
    parts = []
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        if delta:
            parts.append(delta)
            yield "chunk", delta
    yield "done", "".join(parts)


def parse_pr_url(url):
    m = re.match(r"https?://github\.com/([^/]+)/([^/]+)/pull/(\d+)", url.strip())
    if not m:
        raise ValueError(f"Not a GitHub PR URL: {url}")
    return m.group(1), m.group(2), int(m.group(3))


def gh_request(path, method="GET", **kwargs):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    r = requests.request(
        method, f"https://api.github.com{path}", headers=headers, timeout=30, **kwargs
    )
    r.raise_for_status()
    return r.json() if r.text else None


def fetch_pr(owner, repo, num):
    pr = gh_request(f"/repos/{owner}/{repo}/pulls/{num}")
    files = gh_request(f"/repos/{owner}/{repo}/pulls/{num}/files?per_page=100")
    return pr, files


def is_reviewable(filename):
    return not any(re.search(p, filename) for p in SKIP_PATTERNS)


def _preview(text, n=PROMPT_PREVIEW_CHARS):
    return text if len(text) <= n else text[:n] + f"\n... [truncated, {len(text) - n} more chars]"


def triage_files(pr_meta, files):
    """Generator: yields triage events, returns picked list.

    Asks the LLM for a JSON object with reasoning + per-file rationale,
    so the UI can show *why* each file was picked. Falls back to a
    deterministic size-ranked top-N if the JSON parse fails.
    """
    candidates = [f for f in files if is_reviewable(f["filename"])]
    skipped = [f["filename"] for f in files if not is_reviewable(f["filename"])]
    yield {
        "step": "triage_candidates",
        "candidates": [f["filename"] for f in candidates],
        "skipped": skipped,
    }

    if len(candidates) <= MAX_FILES_REVIEWED:
        yield {
            "step": "triage_skipped",
            "msg": f"{len(candidates)} reviewable files ≤ {MAX_FILES_REVIEWED} — no LLM triage needed",
        }
        picks = [{"file": f["filename"], "reason": "Within review budget; no triage needed."} for f in candidates]
        yield {"step": "triage_done", "reasoning": None, "picks": picks}
        return candidates

    summary = "\n".join(
        f"- {f['filename']} (+{f['additions']}/-{f['deletions']})" for f in candidates
    )
    prompt = (
        f"You are triaging files for a code review.\n"
        f"PR title: {pr_meta['title']}\n"
        f"PR description: {pr_meta.get('body') or '(none)'}\n\n"
        f"Files changed:\n{summary}\n\n"
        f"Pick up to {MAX_FILES_REVIEWED} filenames most worth careful review. "
        f"Skip auto-generated files, trivial renames, and pure config/version bumps.\n\n"
        f"Output ONLY this JSON object, no prose:\n"
        f'{{\n'
        f'  "reasoning": "1-2 sentence overall picking strategy",\n'
        f'  "picks": [\n'
        f'    {{"file": "<filename>", "reason": "one short sentence why"}}\n'
        f'  ]\n'
        f'}}'
    )
    yield {"step": "triage_prompt", "prompt_preview": _preview(prompt)}

    try:
        out = chat([{"role": "user", "content": prompt}])
        match = re.search(r"\{[\s\S]*\}", out)
        if match:
            obj = json.loads(match.group())
            picks = obj.get("picks", [])
            reasoning = obj.get("reasoning", "")
            picked_names = {p["file"] for p in picks if "file" in p}
            picked = [f for f in candidates if f["filename"] in picked_names]
            if picked:
                yield {"step": "triage_done", "reasoning": reasoning, "picks": picks[:MAX_FILES_REVIEWED]}
                return picked[:MAX_FILES_REVIEWED]
    except Exception as exc:
        yield {"step": "triage_warn", "msg": f"LLM triage failed ({exc.__class__.__name__}); falling back to size-ranked top-N"}

    fallback = sorted(
        candidates, key=lambda f: -(f.get("additions", 0) + f.get("deletions", 0))
    )[:MAX_FILES_REVIEWED]
    picks = [
        {"file": f["filename"], "reason": f"Size-ranked fallback (+{f['additions']}/-{f['deletions']})"}
        for f in fallback
    ]
    yield {"step": "triage_done", "reasoning": "Deterministic fallback by diff size.", "picks": picks}
    return fallback


def build_file_prompt(pr_meta, f):
    patch = f.get("patch") or ""
    return (
        f"Review this file change from a pull request.\n\n"
        f"PR title: {pr_meta['title']}\n"
        f"File: {f['filename']}\n"
        f"Additions: {f.get('additions', 0)}, Deletions: {f.get('deletions', 0)}\n\n"
        f"Diff (may be truncated):\n```\n{patch[:MAX_PATCH_CHARS]}\n```\n\n"
        f"Write a focused review covering correctness/bugs, naming, edge cases, "
        f"and obvious improvements. Skip pure style nitpicks. If the diff looks "
        f"fine, say so in one line. Use markdown bullets, max 6 bullets."
    )


def build_synthesize_prompt(pr_meta, file_reviews):
    sections = "\n\n".join(
        f"### `{fname}`\n{review}" for fname, review in file_reviews if review
    )
    return (
        f'Finalize a code review for the pull request titled: "{pr_meta["title"]}".\n\n'
        f"Per-file notes:\n{sections}\n\n"
        f"Produce one cohesive markdown review with this structure:\n"
        f"1. **Summary** (2-3 sentences on overall direction and risk)\n"
        f"2. **Key findings** (top 3-5 issues across files, each citing the file)\n"
        f"3. **Per-file notes** (keep the per-file sections as provided)\n\n"
        f"Be direct, no filler."
    )


def post_comment(owner, repo, num, body):
    return gh_request(
        f"/repos/{owner}/{repo}/issues/{num}/comments",
        method="POST",
        json={"body": body},
    )


def run(pr_url, post=False):
    """Generator yielding fine-grained progress events.

    Event kinds emitted:
      step=parse                 — URL parsed
      step=fetch                 — fetching PR via GitHub API
      step=fetch_done            — PR + files retrieved
      step=triage_*              — triage lifecycle (candidates / prompt / done / warn / skipped)
      step=file_start            — starting review of one file (carries filename, prompt_preview)
      step=file_chunk            — streamed token delta for current file
      step=file_done             — file review complete (carries full text, elapsed)
      step=synthesize_start      — starting final synthesis (carries prompt_preview)
      step=synthesize_chunk      — streamed token delta for synthesis
      step=synthesize_done       — synthesis complete (carries full text)
      step=posting               — posting comment to GitHub
      step=done                  — final review + optional comment_url
      step=error                 — fatal error (carries error string)
    """
    t0 = time.time()
    try:
        owner, repo, num = parse_pr_url(pr_url)
        yield {"step": "parse", "owner": owner, "repo": repo, "num": num}

        yield {"step": "fetch", "msg": f"Fetching PR #{num} from {owner}/{repo}"}
        t_fetch = time.time()
        pr_meta, files = fetch_pr(owner, repo, num)
        yield {
            "step": "fetch_done",
            "title": pr_meta["title"],
            "files_count": len(files),
            "elapsed": round(time.time() - t_fetch, 2),
        }

        picked = yield from triage_files(pr_meta, files)
        # `yield from` on a generator returns the generator's return value
        # (PEP 380), but generators called via `yield from` only return on
        # explicit `return`. triage_files returns the picked list above.

        file_reviews = []
        for f in picked:
            prompt = build_file_prompt(pr_meta, f)
            yield {
                "step": "file_start",
                "filename": f["filename"],
                "additions": f.get("additions", 0),
                "deletions": f.get("deletions", 0),
                "prompt_preview": _preview(prompt),
                "diff_chars": len(f.get("patch") or ""),
                "diff_truncated": len(f.get("patch") or "") > MAX_PATCH_CHARS,
            }
            if not f.get("patch"):
                yield {
                    "step": "file_done",
                    "filename": f["filename"],
                    "review": "_No textual diff available (likely a binary or rename-only change)._",
                    "elapsed": 0.0,
                    "token_count": 0,
                }
                file_reviews.append((f["filename"], None))
                continue
            t_file = time.time()
            tokens = 0
            full_text = ""
            for kind, content in chat_stream([{"role": "user", "content": prompt}]):
                if kind == "chunk":
                    tokens += 1
                    yield {
                        "step": "file_chunk",
                        "filename": f["filename"],
                        "delta": content,
                    }
                else:
                    full_text = content
            yield {
                "step": "file_done",
                "filename": f["filename"],
                "review": full_text,
                "elapsed": round(time.time() - t_file, 2),
                "token_count": tokens,
            }
            file_reviews.append((f["filename"], full_text))

        prompt = build_synthesize_prompt(pr_meta, file_reviews)
        yield {"step": "synthesize_start", "prompt_preview": _preview(prompt)}
        t_synth = time.time()
        tokens = 0
        full_text = ""
        for kind, content in chat_stream([{"role": "user", "content": prompt}]):
            if kind == "chunk":
                tokens += 1
                yield {"step": "synthesize_chunk", "delta": content}
            else:
                full_text = content
        yield {
            "step": "synthesize_done",
            "review": full_text,
            "elapsed": round(time.time() - t_synth, 2),
            "token_count": tokens,
        }

        review_text = (
            full_text + "\n\n---\n_Generated by an agent running on io.net Agent Cloud._"
        )
        result = {
            "step": "done",
            "review": review_text,
            "total_elapsed": round(time.time() - t0, 2),
        }
        if post:
            yield {"step": "posting", "msg": "Posting comment to GitHub"}
            c = post_comment(owner, repo, num, review_text)
            result["comment_url"] = c.get("html_url")
        yield result
    except Exception as exc:
        yield {"step": "error", "error": f"{exc.__class__.__name__}: {exc}"}
