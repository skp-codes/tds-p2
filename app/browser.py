"""Render JavaScript pages with a headless browser and return text, HTML and links."""
from playwright.async_api import async_playwright


async def render(url: str, timeout_ms: int = 30000) -> dict:
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--no-sandbox"])
        try:
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            text = await page.inner_text("body")
            html = await page.content()
            links = await page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
            return {"url": page.url, "text": text, "html": html, "links": links}
        finally:
            await browser.close()
