"""Render JavaScript pages with a headless browser and return text, HTML, links and media."""
from playwright.async_api import async_playwright

LINKS_JS = """els => els.map(e => ({text: (e.innerText || '').trim().slice(0, 80), href: e.href}))"""
MEDIA_JS = """els => els.map(e => ({tag: e.tagName.toLowerCase(), src: e.currentSrc || e.src}))
                     .filter(m => m.src)"""


async def render(url: str, timeout_ms: int = 30000) -> dict:
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--no-sandbox"])
        try:
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            text = await page.inner_text("body")
            html = await page.content()
            anchors = await page.eval_on_selector_all("a[href]", LINKS_JS)
            media = await page.eval_on_selector_all("audio, video, source, img, iframe, embed, track", MEDIA_JS)
            return {"url": page.url, "text": text, "html": html,
                    "links": [a["href"] for a in anchors], "anchors": anchors, "media": media}
        finally:
            await browser.close()
