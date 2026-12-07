"""Lightweight Playwright E2E and static compliance tests for the M2 frontend (ZERO .pt loads)."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path
from typing import List
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "\uFE0F"
    "]+",
    flags=re.UNICODE,
)

URL_RE = re.compile(r"https?://[^\s\"'<>`)]+")
BARE_GITHUB_RE = re.compile(r"github\.com/[^\s\"'<>`)]+")
ALLOWED_URL_PREFIXES = (
    "https://github.com/vanchuong2305wind/doancuoi-kiclbai",
    "https://fonts.googleapis.com",
    "https://fonts.gstatic.com",
    "http://www.w3.org/2000/svg",
    "http://127.0.0.1",
    "https://127.0.0.1",
    "http://localhost",
    "https://localhost",
)
ALLOWED_HOSTS = {
    "github.com",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "www.w3.org",
    "127.0.0.1",
    "localhost",
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_until_ready(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # pragma: no cover - startup polling
            last_err = exc
        time.sleep(0.2)
    raise RuntimeError(f"Uvicorn did not become ready at {base_url}: {last_err}")


class TestWebFrontendE2E(unittest.TestCase):
    server_proc: subprocess.Popen[str]
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "web.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_until_ready(cls.base_url, timeout_s=20.0)
        except Exception:
            cls._stop_server()
            raise

    @classmethod
    def _stop_server(cls) -> None:
        proc = getattr(cls, "server_proc", None)
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._stop_server()

    def _fetch_json(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10.0) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_static_files_zero_emoji_and_zero_external_refs(self) -> None:
        # Check ALL files in web/ + web/AST tests + run_web.py for zero emojis
        # (tests/test_tokenizer_lora_dpo_guardrails.py intentionally tests UTF-8 BPE roundtrip on an emoji token)
        emoji_targets: List[Path] = [PROJECT_ROOT / "run_web.py"]
        for path in (PROJECT_ROOT / "web").rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".html", ".css", ".js", ".svg", ".md"}:
                emoji_targets.append(path)
        for name in ("test_web_backend.py", "test_web_frontend.py", "test_no_prebuilt_dl.py"):
            p = PROJECT_ROOT / "tests" / name
            if p.is_file():
                emoji_targets.append(p)

        for path in emoji_targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                EMOJI_RE.search(text),
                f"Emoji character detected in {path}",
            )

        # Check ALL files in web/ and tests/ for forbidden external URLs/refs
        url_scanned = 0
        for root in (PROJECT_ROOT / "web", PROJECT_ROOT / "tests"):
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".py", ".html", ".css", ".js", ".svg", ".md"}:
                    url_scanned += 1
                    text = path.read_text(encoding="utf-8")
                    for match in URL_RE.findall(text):
                        self.assertTrue(
                            any(match.startswith(prefix) for prefix in ALLOWED_URL_PREFIXES),
                            f"Unexpected external URL '{match}' in {path}",
                        )
        self.assertGreaterEqual(len(emoji_targets), 12)
        self.assertGreaterEqual(url_scanned, 12)

    def test_url_allowlist_compliance_all_new_files(self) -> None:
        scan_files: List[Path] = [
            PROJECT_ROOT / "run_web.py",
            PROJECT_ROOT / "tests" / "test_web_backend.py",
            PROJECT_ROOT / "tests" / "test_web_frontend.py",
        ]
        for path in (PROJECT_ROOT / "web").rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".html", ".css", ".js", ".svg", ".md"}:
                scan_files.append(path)

        self.assertGreaterEqual(len(scan_files), 14)
        for path in scan_files:
            text = path.read_text(encoding="utf-8")
            for match in URL_RE.findall(text):
                parsed = urlparse(match)
                self.assertIn(
                    parsed.hostname,
                    ALLOWED_HOSTS,
                    f"Non-allowlisted URL host '{match}' in {path}",
                )
                self.assertTrue(
                    any(match.startswith(prefix) for prefix in ALLOWED_URL_PREFIXES),
                    f"Non-allowlisted URL '{match}' in {path}",
                )
                if parsed.hostname == "www.w3.org":
                    self.assertTrue(
                        match.startswith("http://www.w3.org/2000/svg"),
                        f"Unexpected w3.org URL '{match}' in {path}",
                    )
            for gh_match in BARE_GITHUB_RE.findall(text):
                self.assertTrue(
                    gh_match.startswith("github.com/vanchuong2305wind/doancuoi-kiclbai"),
                    f"Forbidden GitHub reference '{gh_match}' in {path}",
                )
            if path.is_relative_to(PROJECT_ROOT / "web"):
                lowered = text.lower()
                self.assertNotIn("wikitext", lowered, f"Inaccurate dataset reference in {path}")
                self.assertNotIn("openwebtext", lowered, f"Inaccurate dataset reference in {path}")

    def test_playwright_desktop_mobile_interactive_and_zero_pt_load(self) -> None:
        report_payload = self._fetch_json("/api/report")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                # 1. Desktop Viewport (1440x900)
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                page = context.new_page()

                console_errors: List[str] = []
                page_errors: List[str] = []
                failed_responses: List[str] = []
                request_failures: List[str] = []

                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text)
                    if msg.type == "error"
                    else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "response",
                    lambda resp: failed_responses.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400
                    else None,
                )
                page.on(
                    "requestfailed",
                    lambda req: request_failures.append(
                        f"{req.url}: {req.failure}"
                    ),
                )

                resp = page.goto(self.base_url, wait_until="networkidle")
                self.assertIsNotNone(resp)
                self.assertEqual(resp.status, 200)

                # Wait for async /api/report hydration
                page.wait_for_selector("#figures-gallery .figure-card img")
                page.wait_for_selector("#report-table-stage table.data-table")
                page.wait_for_selector("#error-cases-grid .error-card")

                # Font family check
                font_family = page.evaluate(
                    "() => getComputedStyle(document.body).fontFamily"
                )
                self.assertIn("Be Vietnam Pro", font_family)

                # Desktop horizontal overflow & overlap sanity
                desktop_layout = page.evaluate(
                    """() => {
                      const overflow = document.documentElement.scrollWidth > window.innerWidth + 2;
                      const navRects = Array.from(document.querySelectorAll('#primary-nav a'))
                        .map(a => a.getBoundingClientRect());
                      let navOverlap = false;
                      for (let i = 0; i < navRects.length - 1; i++) {
                        if (navRects[i].right > navRects[i + 1].left + 1 &&
                            Math.abs(navRects[i].top - navRects[i + 1].top) < 8) {
                          navOverlap = true;
                        }
                      }
                      return {
                        scrollWidth: document.documentElement.scrollWidth,
                        innerWidth: window.innerWidth,
                        overflow,
                        navOverlap,
                      };
                    }"""
                )
                self.assertFalse(
                    desktop_layout["overflow"],
                    f"Desktop horizontal overflow: {desktop_layout}",
                )
                self.assertFalse(desktop_layout["navOverlap"], "Nav links overlap on desktop")

                # All 6 figures loaded with naturalWidth > 0
                img_status = page.evaluate(
                    """() => Array.from(document.querySelectorAll('#figures-gallery img')).map(img => ({
                      src: img.getAttribute('src'),
                      complete: img.complete,
                      naturalWidth: img.naturalWidth,
                    }))"""
                )
                self.assertEqual(len(img_status), 6)
                for img in img_status:
                    self.assertTrue(img["complete"], f"Image not complete: {img}")
                    self.assertGreater(img["naturalWidth"], 0, f"Broken image: {img}")

                # Verify key sections & rendered counts
                self.assertEqual(page.locator("#pipeline-track .stage-node").count(), 6)
                self.assertEqual(page.locator("#training-charts-grid svg.chart-svg").count(), 3)
                self.assertEqual(page.locator("#error-cases-grid .error-card").count(), 6)
                self.assertEqual(page.locator("#qa-accordion .qa-item").count(), 10)
                self.assertEqual(page.locator("#demo-variant option").count(), 4)
                self.assertEqual(page.locator("input[name='compare-variant']").count(), 4)
                self.assertTrue(page.locator("#toggle-guardrails").is_visible())
                self.assertTrue(page.locator("#toggle-kv-cache").is_visible())

                # Verify rendered text contains zero emojis and exact report numbers
                body_text = page.evaluate("() => document.body.innerText")
                self.assertIsNone(EMOJI_RE.search(body_text), "Emoji found in rendered DOM text")
                self.assertIn("27.009.536", body_text)
                self.assertIn("Văn Chương Nguyễn", body_text)

                # Test interactive Pipeline stage click
                page.click('[data-stage-id="kv_cache"]')
                self.assertIn("DynamicKVCache O(T)", page.locator("#pipeline-detail").inner_text())

                # Test interactive Report tabs & exact /api/report data parity in DOM
                page.click('[data-report-tab="kv_cache"]')
                kv_text = page.locator("#report-table-stage").inner_text()
                self.assertIn("67,35", kv_text)
                self.assertIn("9,67", kv_text)
                self.assertIn("2.289e-5", kv_text)

                page.click('[data-report-tab="sft_peft"]')
                sft_text = page.locator("#report-table-stage").inner_text()
                self.assertIn("18,04", sft_text)
                self.assertIn("120.832", sft_text)

                page.click('[data-report-tab="dpo"]')
                dpo_text = page.locator("#report-table-stage").inner_text()
                self.assertIn("33,0506", dpo_text)
                self.assertIn("0,2687", dpo_text)

                page.click('[data-report-tab="judge"]')
                judge_text = page.locator("#report-table-stage").inner_text()
                self.assertIn("53,31%", judge_text)
                self.assertIn("Qwen/Qwen2.5-3B-Instruct", judge_text)
                diag_cells = page.locator("#h2h-matrix-slot td.num.muted-note").count()
                self.assertGreaterEqual(diag_cells, 1)

                page.click('[data-report-tab="safety"]')
                safety_text = page.locator("#report-table-stage").inner_text()
                self.assertIn("88,68%", safety_text)
                self.assertIn("33,77%", safety_text)
                self.assertIn("5,21%", safety_text)

                # Test DPO SVG curve switcher
                page.select_option("#dpo-curve-metric", "reward_margin")
                self.assertIn(
                    "Reward Margin",
                    page.locator("#dpo-svg-slot svg").get_attribute("aria-label") or "",
                )

                # Test Figure Lightbox open & Escape close
                page.locator("#figures-gallery .figure-thumb-btn").first.click()
                self.assertFalse(page.locator("#figure-lightbox").is_hidden())
                page.keyboard.press("Escape")
                self.assertTrue(page.locator("#figure-lightbox").is_hidden())

                # Test Q&A accordion toggle
                second_qa_btn = page.locator("#qa-accordion .qa-item").nth(1).locator(".qa-trigger")
                second_qa_btn.click()
                self.assertEqual(second_qa_btn.get_attribute("aria-expanded"), "true")

                # Test Guardrail Probe UI with use_neural=false (ZERO .pt loads)
                page.click('[data-demo-tab="probe"]')
                self.assertFalse(page.locator("#probe-use-neural").is_checked())
                page.click("#btn-run-probe")
                page.wait_for_function(
                    "() => document.querySelector('#probe-output-container').innerText.includes('PROMPT_INJECTION')"
                )
                probe_out = page.locator("#probe-output-container").inner_text()
                self.assertIn("normalized_obfuscation", probe_out)
                self.assertIn("Tắt (0 MB)", probe_out)

                # Test empty/whitespace probe validation message
                saved_probe_val = page.locator("#probe-text").input_value()
                page.fill("#probe-text", "   ")
                page.click("#btn-run-probe")
                self.assertIn(
                    "Vui lòng nhập văn bản",
                    page.locator("#probe-output-container").inner_text(),
                )
                page.fill("#probe-text", saved_probe_val)

                # Test Unload RAM button
                page.click("#btn-unload-ram")
                page.wait_for_function(
                    "() => document.querySelector('#demo-status-text').innerText.includes('giải phóng')"
                )

                # 2. Mobile Viewport (390x844)
                mobile_ctx = browser.new_context(viewport={"width": 390, "height": 844})
                mobile_page = mobile_ctx.new_page()
                mobile_page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text)
                    if msg.type == "error"
                    else None,
                )
                mobile_page.on("pageerror", lambda err: page_errors.append(str(err)))
                mobile_page.on(
                    "response",
                    lambda resp: failed_responses.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400
                    else None,
                )

                m_resp = mobile_page.goto(self.base_url, wait_until="networkidle")
                self.assertEqual(m_resp.status, 200)
                mobile_page.wait_for_selector("#figures-gallery .figure-card img")
                mobile_page.wait_for_selector("#report-table-stage table.data-table")

                mobile_layout = mobile_page.evaluate(
                    """() => ({
                      scrollWidth: document.documentElement.scrollWidth,
                      innerWidth: window.innerWidth,
                      overflow: document.documentElement.scrollWidth > window.innerWidth + 2,
                    })"""
                )
                self.assertFalse(
                    mobile_layout["overflow"],
                    f"Mobile horizontal overflow: {mobile_layout}",
                )

                # Verify mobile menu toggle works cleanly
                mobile_page.click("#mobile-nav-toggle")
                self.assertTrue(
                    mobile_page.evaluate(
                        "() => document.getElementById('primary-nav').classList.contains('is-open')"
                    )
                )

                mobile_ctx.close()

                # 3. Extreme Narrow Mobile Viewport (320x568)
                narrow_ctx = browser.new_context(viewport={"width": 320, "height": 568})
                narrow_page = narrow_ctx.new_page()
                narrow_page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text)
                    if msg.type == "error"
                    else None,
                )
                narrow_page.on("pageerror", lambda err: page_errors.append(str(err)))
                narrow_page.on(
                    "response",
                    lambda resp: failed_responses.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400
                    else None,
                )

                n_resp = narrow_page.goto(self.base_url, wait_until="networkidle")
                self.assertEqual(n_resp.status, 200)
                narrow_page.wait_for_selector("#figures-gallery .figure-card img")
                narrow_page.wait_for_selector("#report-table-stage table.data-table")

                narrow_layout = narrow_page.evaluate(
                    """() => ({
                      scrollWidth: document.documentElement.scrollWidth,
                      innerWidth: window.innerWidth,
                      overflow: document.documentElement.scrollWidth > window.innerWidth + 2,
                    })"""
                )
                self.assertFalse(
                    narrow_layout["overflow"],
                    f"320x568 horizontal overflow: {narrow_layout}",
                )

                narrow_ctx.close()
                context.close()

                self.assertEqual(console_errors, [], f"Console errors: {console_errors}")
                self.assertEqual(page_errors, [], f"Uncaught page errors: {page_errors}")
                self.assertEqual(failed_responses, [], f"Failed HTTP responses: {failed_responses}")
                self.assertEqual(request_failures, [], f"Failed requests: {request_failures}")
            finally:
                browser.close()

        # Confirm ZERO .pt models, classifier, or tokenizer were loaded
        health_after = self._fetch_json("/api/health")
        self.assertIsNone(health_after["active_model"])
        self.assertFalse(health_after["classifier_loaded"])
        self.assertFalse(health_after["tokenizer_loaded"])
        self.assertEqual(len(report_payload["figures"]), 6)


if __name__ == "__main__":
    unittest.main()
