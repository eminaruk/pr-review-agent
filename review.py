"""CLI for the PR review agent.

Runs the agent locally, in-process. LLM calls go to io.net's Intelligence
API. No server, no deployment, no persistent process.

Usage:
    python review.py https://github.com/owner/repo/pull/123
    python review.py <url> --post     # also post the review as a PR comment
"""

import argparse
import os
import sys

import agent


STEP_LABEL = {
    "fetch": "[fetch] ",
    "triage": "[triage]",
    "triaged": "[picked]",
    "review": "[review]",
    "synthesize": "[synth] ",
    "posting": "[post]  ",
    "done": "[done]  ",
    "error": "[error] ",
}


def main():
    p = argparse.ArgumentParser(
        description="Review a GitHub PR using an agent powered by io.net."
    )
    p.add_argument("pr_url", help="GitHub PR URL")
    p.add_argument(
        "--post",
        action="store_true",
        help="Post the final review as a comment on the PR (requires GITHUB_TOKEN)",
    )
    args = p.parse_args()

    print(f"Target: {args.pr_url}")
    print(f"Model:  {agent.IO_MODEL}")
    print()

    final = None
    for event in agent.run(args.pr_url, post=args.post):
        step = event.get("step", "?")
        label = STEP_LABEL.get(step, f"[{step}]")
        if step == "done":
            final = event
            continue
        if step == "error":
            print(f"{label} {event.get('error', '')}", file=sys.stderr)
            sys.exit(1)
        msg = event.get("msg", "")
        if msg:
            print(f"{label} {msg}")
        if step == "triaged":
            for fname in event.get("files", []):
                print(f"         - {fname}")

    if final:
        print()
        print("=" * 72)
        print(final["review"])
        print("=" * 72)
        if "comment_url" in final:
            print()
            print(f"Posted: {final['comment_url']}")


if __name__ == "__main__":
    main()
