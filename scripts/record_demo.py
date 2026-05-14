"""Record a Playwright demo video of the PR Review Agent in action.

Assumes Streamlit is already running at http://localhost:8501 (start it
separately with `streamlit run app.py`). Drives the UI end-to-end with
a real PR URL and saves a .webm screen recording of the whole flow.

Usage:
    python scripts/record_demo.py [PR_URL] [--out OUT.webm]

Defaults to psf/requests#7433 (the verified PR from the README).
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout


DEFAULT_PR = "https://github.com/psf/requests/pull/7433"
APP_URL = "http://localhost:8501"
VIEWPORT = {"width": 1440, "height": 900}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pr_url", nargs="?", default=DEFAULT_PR, help="GitHub PR URL to review")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "demo.webm"),
                   help="Output .webm path")
    p.add_argument("--app", default=APP_URL, help="Streamlit URL")
    p.add_argument("--max-wait", type=int, default=180, help="Max seconds to wait for completion")
    args = p.parse_args()

    out_path = Path(args.out).resolve()
    video_dir = out_path.parent / "_pw_video_raw"
    video_dir.mkdir(exist_ok=True)

    print(f"[record] PR URL : {args.pr_url}")
    print(f"[record] App URL: {args.app}")
    print(f"[record] Output : {out_path}")
    print(f"[record] Recording into temp dir: {video_dir}")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=str(video_dir),
            record_video_size=VIEWPORT,
        )
        page = context.new_page()

        print("[record] navigating to app...")
        page.goto(args.app, wait_until="networkidle")

        # Streamlit text inputs render late — wait for the URL input.
        url_input = page.locator('input[aria-label="GitHub Pull Request URL"]')
        url_input.wait_for(state="visible", timeout=20_000)

        # Brief intro pause so viewers can read the initial state.
        page.wait_for_timeout(1800)

        print("[record] filling PR URL...")
        url_input.click()
        url_input.fill(args.pr_url)
        page.wait_for_timeout(800)

        print("[record] clicking Review button...")
        review_btn = page.get_by_role("button", name="▶  Review")
        review_btn.click()

        # Wait for the agent to finish. We detect completion by polling
        # for the "Final Review" heading that the app renders at the end.
        print("[record] waiting for completion...")
        t0 = time.time()
        final_locator = page.get_by_text("📝 Final Review", exact=False)
        try:
            final_locator.wait_for(state="visible", timeout=args.max_wait * 1000)
            elapsed = time.time() - t0
            print(f"[record] ✓ completion detected in {elapsed:.1f}s")
        except PWTimeout:
            elapsed = time.time() - t0
            print(f"[record] ✗ timed out after {elapsed:.1f}s — saving partial video")

        # Pause on the final state so the recording ends on a clean frame.
        page.wait_for_timeout(2500)

        # Scroll to the top so the video also captures the agent execution
        # panel at the end (helps when reviewing the recording).
        page.evaluate("window.scrollTo({ top: 0, behavior: 'smooth' })")
        page.wait_for_timeout(2500)

        # Scroll to the final review and end on it.
        page.evaluate("document.querySelector('h3')?.scrollIntoView({ behavior: 'smooth', block: 'start' })")
        page.wait_for_timeout(1500)

        video = page.video
        context.close()
        browser.close()

        if video is None:
            print("[record] ERROR: no video object returned", file=sys.stderr)
            sys.exit(1)

        raw_path = Path(video.path())
        print(f"[record] raw video at {raw_path} ({raw_path.stat().st_size / 1024:.1f} KiB)")
        if out_path.exists():
            out_path.unlink()
        shutil.move(str(raw_path), str(out_path))
        # Clean up the temp dir if empty.
        try:
            video_dir.rmdir()
        except OSError:
            pass

        print(f"[record] ✓ saved {out_path}")
        print(f"[record]   size: {out_path.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
