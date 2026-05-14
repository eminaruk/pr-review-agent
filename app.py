"""Streamlit GUI for the PR review agent.

Run with:  streamlit run app.py
"""

import os
from pathlib import Path

import streamlit as st

_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

import agent  # noqa: E402  (must follow env load)


st.set_page_config(page_title="PR Review Agent", layout="centered")

st.title("PR Review Agent")
st.caption("An AI code-review agent powered by **io.net** Intelligence API")

with st.sidebar:
    st.subheader("Configuration")
    st.markdown(f"**Endpoint**\n\n`{agent.IO_BASE_URL}`")
    st.markdown(f"**Model**\n\n`{agent.IO_MODEL}`")
    has_io = bool(agent.IO_API_KEY)
    has_gh = bool(agent.GITHUB_TOKEN)
    st.markdown(
        f"**io.net API key:** {'configured' if has_io else ':red[missing]'}"
    )
    st.markdown(
        f"**GitHub token:** {'configured' if has_gh else 'not set'}"
    )
    st.divider()
    st.caption(
        "LLM inference runs on io.net's infrastructure via the Intelligence "
        "API. The agent orchestration runs locally."
    )

pr_url = st.text_input(
    "GitHub Pull Request URL",
    placeholder="https://github.com/owner/repo/pull/123",
)

col1, col2 = st.columns([2, 1])
with col1:
    post = st.checkbox(
        "Also post the review as a PR comment",
        value=False,
        disabled=not has_gh,
        help="Requires GITHUB_TOKEN with `public_repo` (or `repo`) scope.",
    )
with col2:
    submit = st.button(
        "Review",
        type="primary",
        use_container_width=True,
        disabled=not has_io,
    )

if not has_io:
    st.warning(
        "`IO_API_KEY` is not set. Copy `.env.example` to `.env`, fill in your "
        "io.net Intelligence API key, then restart Streamlit."
    )

STEP_LABELS = {
    "fetch": "Fetching PR",
    "triage": "Triaging files",
    "triaged": "Files picked for review",
    "review": "Reviewing file",
    "synthesize": "Synthesizing final review",
    "posting": "Posting comment",
}

if submit and pr_url.strip():
    review_text = None
    comment_url = None
    error = None

    with st.status("Running agent...", expanded=True) as status:
        try:
            for event in agent.run(pr_url.strip(), post=post):
                step = event.get("step", "")
                msg = event.get("msg", "")

                if step == "done":
                    review_text = event["review"]
                    if "comment_url" in event:
                        comment_url = event["comment_url"]
                    status.update(label="Review complete", state="complete")
                    break
                if step == "error":
                    error = event.get("error", "Unknown error")
                    status.update(label="Failed", state="error")
                    break
                if step == "triaged":
                    st.write(f"**{STEP_LABELS.get(step, step)}** — {msg}")
                    for f in event.get("files", []):
                        st.write(f"- `{f}`")
                else:
                    label = STEP_LABELS.get(step, step.title() or "...")
                    st.write(f"**{label}** — {msg}")
        except Exception as exc:
            error = str(exc)
            status.update(label="Failed", state="error")

    if error:
        st.error(error)
    elif review_text:
        st.divider()
        st.markdown(review_text)
        if comment_url:
            st.success(f"Posted to GitHub: [{comment_url}]({comment_url})")
