#!/usr/bin/env python3
"""Capture README screenshots of the running app (needs: pip install playwright).

    python scripts/take_screenshots.py
"""
import os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("VCSTUDIO_WATERMARK_KEY", "screenshot-key")

import app as A  # noqa: E402
from vcstudio.cloner import get_backend  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

OUT = ROOT / "docs" / "images"
demo, lk = A.build_app(get_backend("mock"))
demo.launch(server_name="127.0.0.1", server_port=7890, prevent_thread_lock=True, quiet=True, **lk)
def shoot(pg, name, **kw):
    pg.screenshot(path=str(OUT / name), **kw)


def generate(pg):
    pg.goto("http://127.0.0.1:7890"); pg.wait_for_timeout(2500)
    pg.get_by_role("button", name=re.compile("bundled sample")).click(); pg.wait_for_timeout(1500)
    pg.get_by_label(re.compile("Whose voice")).fill("Demo Speaker")
    pg.get_by_role("checkbox").first.check()
    pg.get_by_role("button", name=re.compile("Generate speech")).click()
    pg.wait_for_selector("text=Your audio is ready", timeout=90000); pg.wait_for_timeout(2500)


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1360, "height": 900})
    pg.goto("http://127.0.0.1:7890"); pg.wait_for_timeout(2500)
    shoot(pg, "ui_studio_empty.png")
    generate(pg)
    shoot(pg, "ui_studio_result.png", full_page=True)
    pg.get_by_role("tab", name=re.compile("Analyzer")).first.click(); pg.wait_for_timeout(800)
    shoot(pg, "ui_analyzer.png")
    pm = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
    generate(pm)
    shoot(pm, "ui_mobile_result.png", full_page=True)
    pd = b.new_page(viewport={"width": 1360, "height": 900}, color_scheme="dark")
    pd.goto("http://127.0.0.1:7890/?__theme=dark"); pd.wait_for_timeout(2500)
    shoot(pd, "ui_studio_dark.png")
    b.close()
demo.close()
print("wrote", *sorted(p.name for p in OUT.glob("ui_*.png")))
