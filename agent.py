"""PR Review Agent.

Fetches a GitHub PR, triages which files to read carefully, generates a
per-file review with an LLM hosted on io.net Intelligence API, then
synthesizes a final markdown review. Optionally posts the review back
to the PR as an issue comment.

The function `run(pr_url, post)` is a generator that yields progress events;
this lets the FastAPI layer stream them as NDJSON.
"""

import json
import os
import re

import requests
from openai import OpenAI

IO_BASE_URL = os.getenv("IO_BASE_URL", "https://api.intelligence.io.solutions/api/v1")
IO_API_KEY = os.getenv("IO_API_KEY")
IO_MODEL = os.getenv("IO_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

MAX_FILES_REVIEWED = 8
MAX_PATCH_CHARS = 6000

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
    kwargs.setdefault("temperature", 0.3)
    resp = _llm().chat.completions.create(model=IO_MODEL, messages=messages, **kwargs)
    return resp.choices[0].message.content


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


def triage_files(pr_meta, files):
    """Decide which files deserve a careful read. Falls back to size-ranked top-N."""
    candidates = [f for f in files if is_reviewable(f["filename"])]
    if len(candidates) <= MAX_FILES_REVIEWED:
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
        f"Skip auto-generated files, trivial renames, and pure config/version bumps. "
        f"Output ONLY a JSON array of filename strings, no prose."
    )
    try:
        out = chat([{"role": "user", "content": prompt}])
        match = re.search(r"\[[\s\S]*\]", out)
        if match:
            picked_names = set(json.loads(match.group()))
            picked = [f for f in candidates if f["filename"] in picked_names]
            if picked:
                return picked[:MAX_FILES_REVIEWED]
    except Exception:
        pass
    return sorted(
        candidates, key=lambda f: -(f.get("additions", 0) + f.get("deletions", 0))
    )[:MAX_FILES_REVIEWED]


def review_file(pr_meta, f):
    patch = f.get("patch") or ""
    if not patch:
        return None
    prompt = (
        f"Review this file change from a pull request.\n\n"
        f"PR title: {pr_meta['title']}\n"
        f"File: {f['filename']}\n"
        f"Additions: {f.get('additions', 0)}, Deletions: {f.get('deletions', 0)}\n\n"
        f"Diff (may be truncated):\n```\n{patch[:MAX_PATCH_CHARS]}\n```\n\n"
        f"Write a focused review covering correctness/bugs, naming, edge cases, "
        f"and obvious improvements. Skip pure style nitpicks. If the diff looks "
        f"fine, say so in one line. Use markdown bullets, max 6 bullets."
    )
    return chat([{"role": "user", "content": prompt}])


def synthesize(pr_meta, file_reviews):
    sections = "\n\n".join(
        f"### `{fname}`\n{review}" for fname, review in file_reviews if review
    )
    if not sections:
        return "_No reviewable changes were found in this PR._"
    prompt = (
        f'Finalize a code review for the pull request titled: "{pr_meta["title"]}".\n\n'
        f"Per-file notes:\n{sections}\n\n"
        f"Produce one cohesive markdown review with this structure:\n"
        f"1. **Summary** (2-3 sentences on overall direction and risk)\n"
        f"2. **Key findings** (top 3-5 issues across files, each citing the file)\n"
        f"3. **Per-file notes** (keep the per-file sections as provided)\n\n"
        f"Be direct, no filler."
    )
    return chat([{"role": "user", "content": prompt}])


def post_comment(owner, repo, num, body):
    return gh_request(
        f"/repos/{owner}/{repo}/issues/{num}/comments",
        method="POST",
        json={"body": body},
    )


def run(pr_url, post=False):
    """Generator yielding progress events. The final event has step='done'."""
    owner, repo, num = parse_pr_url(pr_url)
    yield {"step": "fetch", "msg": f"Fetching PR #{num} from {owner}/{repo}"}
    pr_meta, files = fetch_pr(owner, repo, num)

    yield {"step": "triage", "msg": f"{len(files)} files changed; triaging"}
    picked = triage_files(pr_meta, files)
    yield {
        "step": "triaged",
        "msg": f"Will review {len(picked)} files",
        "files": [f["filename"] for f in picked],
    }

    file_reviews = []
    for f in picked:
        yield {"step": "review", "msg": f"Reviewing {f['filename']}"}
        file_reviews.append((f["filename"], review_file(pr_meta, f)))

    yield {"step": "synthesize", "msg": "Synthesizing final review"}
    final = synthesize(pr_meta, file_reviews)
    review_text = (
        final + "\n\n---\n_Generated by an agent running on io.net Agent Cloud._"
    )

    result = {"step": "done", "review": review_text}
    if post:
        yield {"step": "posting", "msg": "Posting comment to GitHub"}
        c = post_comment(owner, repo, num, review_text)
        result["comment_url"] = c.get("html_url")
    yield result
