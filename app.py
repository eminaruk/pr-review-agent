"""Streamlit GUI for the PR review agent — agent-visible edition.

Run with:  streamlit run app.py

This UI is built around making the agent's work *visible*:
  • Per-file reviews stream in token-by-token into their own expanders.
  • Triage decisions show the LLM's reasoning + per-file rationale.
  • Sidebar shows a live timestamped agent log, live metrics, and a
    preview of the most recent prompt sent to the LLM.
"""

import os
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import agent  # noqa: E402  (must follow env load)


st.set_page_config(page_title="PR Review Agent", layout="wide", page_icon="🔍")

st.markdown(
    """
    <style>
      .stApp [data-testid="stMetricLabel"] { font-size: 0.78rem; }
      .agent-log {
        font-family: ui-monospace, "Cascadia Mono", "Consolas", monospace;
        font-size: 0.78rem;
        line-height: 1.45;
        max-height: 320px;
        overflow-y: auto;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 6px;
        padding: 10px 12px;
        white-space: pre-wrap;
      }
      .step-card {
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        background: rgba(255,255,255,0.02);
      }
      .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 8px;
      }
      .badge-pending { background: #3a3a3a; color: #ccc; }
      .badge-running { background: #1f4e79; color: #cde; }
      .badge-done    { background: #1a5e2a; color: #cfe; }
      .badge-error   { background: #6b2222; color: #fcc; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔍 PR Review Agent")
st.caption(
    "An AI code-review agent showing its work — orchestration runs locally, "
    "LLM inference runs on **io.net Intelligence API**."
)

if "log_lines" not in st.session_state:
    st.session_state.log_lines = []
if "last_review" not in st.session_state:
    st.session_state.last_review = None
if "last_comment_url" not in st.session_state:
    st.session_state.last_comment_url = None


def log(line: str):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.log_lines.append(f"{ts}  {line}")


with st.sidebar:
    st.subheader("⚙️ Configuration")
    st.markdown(f"**Endpoint**\n\n`{agent.IO_BASE_URL}`")
    st.markdown(f"**Model**\n\n`{agent.IO_MODEL}`")
    has_io = bool(agent.IO_API_KEY)
    has_gh = bool(agent.GITHUB_TOKEN)
    st.markdown(f"**io.net key:** {'✅ configured' if has_io else '❌ missing'}")
    st.markdown(f"**GitHub token:** {'✅ configured' if has_gh else '➖ not set'}")
    st.divider()
    st.subheader("📊 Live Metrics")
    metrics_slot = st.empty()
    st.divider()
    st.subheader("🧠 Agent Log")
    log_slot = st.empty()
    st.divider()
    st.subheader("📜 Current Prompt")
    prompt_slot = st.empty()


def render_metrics(files_done, files_total, tokens, elapsed):
    with metrics_slot.container():
        c1, c2 = st.columns(2)
        c1.metric("Files", f"{files_done}/{files_total}" if files_total else "—")
        c2.metric("Tokens", tokens)
        c3, c4 = st.columns(2)
        c3.metric("Elapsed", f"{elapsed:.1f}s")
        c4.metric("Tok/s", f"{(tokens / elapsed):.0f}" if elapsed > 0 else "—")


def render_log():
    body = "\n".join(st.session_state.log_lines[-60:])
    log_slot.markdown(f'<div class="agent-log">{body or "(idle)"}</div>', unsafe_allow_html=True)


def render_prompt(text):
    if not text:
        prompt_slot.markdown("_(no prompt yet)_")
        return
    with prompt_slot.container():
        with st.expander("Show prompt", expanded=False):
            st.code(text, language="markdown")


render_metrics(0, 0, 0, 0.0)
render_log()
render_prompt(None)

st.divider()
col_url, col_btn = st.columns([4, 1])
with col_url:
    pr_url = st.text_input(
        "GitHub Pull Request URL",
        placeholder="https://github.com/owner/repo/pull/123",
        label_visibility="collapsed",
    )
with col_btn:
    submit = st.button(
        "▶  Review",
        type="primary",
        use_container_width=True,
        disabled=not has_io,
    )

post_col1, _ = st.columns([2, 2])
with post_col1:
    post = st.checkbox(
        "Also post the review as a PR comment",
        value=False,
        disabled=not has_gh,
        help="Requires GITHUB_TOKEN with `public_repo` (or `repo`) scope.",
    )

if not has_io:
    st.warning(
        "`IO_API_KEY` is not set. Copy `.env.example` to `.env`, fill in your "
        "io.net Intelligence API key, then restart Streamlit."
    )

steps_container = st.container()
final_container = st.container()


def step_card(slot, n, title, state="pending"):
    badge_map = {
        "pending": ('badge-pending', '⏳ pending'),
        "running": ('badge-running', '▶ running'),
        "done":    ('badge-done',    '✓ done'),
        "error":   ('badge-error',   '✗ error'),
    }
    cls, label = badge_map[state]
    slot.markdown(
        f'<div class="step-card"><b>Step {n} — {title}</b>'
        f'<span class="badge {cls}">{label}</span></div>',
        unsafe_allow_html=True,
    )


if submit and pr_url.strip():
    st.session_state.log_lines = []
    st.session_state.last_review = None
    st.session_state.last_comment_url = None

    files_done = 0
    files_total = 0
    total_tokens = 0
    t_start = time.time()

    with steps_container:
        st.subheader("Agent execution")

        s1_head = st.empty()
        s1_body = st.container()
        step_card(s1_head, 1, "Parse & fetch PR", "running")

        s2_head = st.empty()
        s2_body = st.container()
        step_card(s2_head, 2, "Triage files", "pending")

        s3_head = st.empty()
        s3_body = st.container()
        step_card(s3_head, 3, "Per-file review", "pending")

        s4_head = st.empty()
        s4_body = st.container()
        step_card(s4_head, 4, "Synthesize final review", "pending")

    file_slots = {}      # filename -> (expander, st.empty() for body, accumulator)
    synth_slot = None
    synth_text = ""

    def tick():
        render_metrics(files_done, files_total, total_tokens, time.time() - t_start)
        render_log()

    try:
        for event in agent.run(pr_url.strip(), post=post):
            step = event.get("step", "")

            if step == "parse":
                log(f"parse     ✓ {event['owner']}/{event['repo']}#{event['num']}")
                tick()

            elif step == "fetch":
                log(f"fetch     ▶ {event['msg']}")
                tick()

            elif step == "fetch_done":
                log(f"fetch     ✓ '{event['title'][:48]}' ({event['files_count']} files, {event['elapsed']}s)")
                with s1_body:
                    st.markdown(
                        f"- **Title:** {event['title']}\n"
                        f"- **Files changed:** {event['files_count']}\n"
                        f"- **Fetch time:** {event['elapsed']}s"
                    )
                step_card(s1_head, 1, "Parse & fetch PR", "done")
                step_card(s2_head, 2, "Triage files", "running")
                tick()

            elif step == "triage_candidates":
                log(f"triage    ▶ {len(event['candidates'])} reviewable, {len(event['skipped'])} skipped")
                with s2_body:
                    if event["skipped"]:
                        st.markdown(f"**Skipped** ({len(event['skipped'])}): " +
                                    ", ".join(f"`{n}`" for n in event["skipped"][:6]) +
                                    (" ..." if len(event["skipped"]) > 6 else ""))

            elif step == "triage_skipped":
                log(f"triage    · {event['msg']}")

            elif step == "triage_prompt":
                log("triage    · sending triage prompt to LLM")
                render_prompt(event["prompt_preview"])

            elif step == "triage_warn":
                log(f"triage    ! {event['msg']}")

            elif step == "triage_done":
                files_total = len(event["picks"])
                log(f"triage    ✓ {files_total} files picked")
                with s2_body:
                    if event.get("reasoning"):
                        st.markdown(f"**Agent reasoning:** _{event['reasoning']}_")
                    st.markdown("**Selected files:**")
                    for p in event["picks"]:
                        st.markdown(f"- `{p['file']}` — {p.get('reason', '')}")
                step_card(s2_head, 2, "Triage files", "done")
                step_card(s3_head, 3, f"Per-file review (0/{files_total})", "running")
                tick()

            elif step == "file_start":
                fname = event["filename"]
                log(f"review    ▶ {fname}  (+{event['additions']}/-{event['deletions']}, "
                    f"{event['diff_chars']} diff chars"
                    + (", truncated" if event["diff_truncated"] else "")
                    + ")")
                render_prompt(event["prompt_preview"])
                with s3_body:
                    exp = st.expander(f"📄  {fname}   ⏳ streaming...", expanded=True)
                    with exp:
                        body_slot = st.empty()
                        body_slot.markdown("_(waiting for first token...)_")
                    file_slots[fname] = {"slot": body_slot, "acc": "", "exp": exp}
                tick()

            elif step == "file_chunk":
                fname = event["filename"]
                slot = file_slots.get(fname)
                if slot is not None:
                    slot["acc"] += event["delta"]
                    slot["slot"].markdown(slot["acc"])
                total_tokens += 1
                # Throttle metric updates so we don't redraw the sidebar on every single token.
                if total_tokens % 6 == 0:
                    tick()

            elif step == "file_done":
                files_done += 1
                fname = event["filename"]
                log(f"review    ✓ {fname}  ({event['elapsed']}s, {event['token_count']} chunks)")
                slot = file_slots.get(fname)
                if slot is not None:
                    slot["slot"].markdown(event["review"])
                step_card(
                    s3_head, 3,
                    f"Per-file review ({files_done}/{files_total})",
                    "running" if files_done < files_total else "done",
                )
                if files_done >= files_total:
                    step_card(s4_head, 4, "Synthesize final review", "running")
                tick()

            elif step == "synthesize_start":
                log("synth     ▶ asking LLM to synthesize a cohesive review")
                render_prompt(event["prompt_preview"])
                with s4_body:
                    synth_slot = st.empty()
                    synth_slot.markdown("_(waiting for first token...)_")
                synth_text = ""
                tick()

            elif step == "synthesize_chunk":
                synth_text += event["delta"]
                if synth_slot is not None:
                    synth_slot.markdown(synth_text)
                total_tokens += 1
                if total_tokens % 6 == 0:
                    tick()

            elif step == "synthesize_done":
                log(f"synth     ✓ ({event['elapsed']}s, {event['token_count']} chunks)")
                if synth_slot is not None:
                    synth_slot.markdown(event["review"])
                step_card(s4_head, 4, "Synthesize final review", "done")
                tick()

            elif step == "posting":
                log("post      ▶ publishing comment to GitHub")
                tick()

            elif step == "done":
                st.session_state.last_review = event["review"]
                st.session_state.last_comment_url = event.get("comment_url")
                log(f"done      ✓ total {event.get('total_elapsed', '?')}s")
                tick()
                break

            elif step == "error":
                log(f"ERROR     ✗ {event['error']}")
                step_card(s3_head, 3, "Per-file review", "error")
                st.error(event["error"])
                tick()
                break
    except Exception as exc:
        log(f"ERROR     ✗ {exc.__class__.__name__}: {exc}")
        st.error(f"{exc.__class__.__name__}: {exc}")

    render_log()
    render_metrics(files_done, files_total, total_tokens, time.time() - t_start)

if st.session_state.last_review:
    with final_container:
        st.divider()
        st.subheader("📝 Final Review")
        st.markdown(st.session_state.last_review)
        if st.session_state.last_comment_url:
            st.success(
                f"Posted to GitHub: [{st.session_state.last_comment_url}]"
                f"({st.session_state.last_comment_url})"
            )
