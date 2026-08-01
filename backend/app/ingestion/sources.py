"""
Domain data connectors.
- News: RSS feeds from Indian financial media, filtered by ticker/company name mention.
- Fundamentals: screener.in, scraped respectfully (rate-limited, single page per stock,
  cached by the unique-constraint on (stock, date, source) so we never hit it twice a day
  for the same stock).
"""
import asyncio
import datetime as dt
import httpx
import feedparser
from bs4 import BeautifulSoup
from tenacity import retry, wait_exponential, stop_after_attempt

RSS_FEEDS = [
    ("Economic Times", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("Moneycontrol", "https://www.moneycontrol.com/rss/business.xml"),
    ("LiveMint", "https://www.livemint.com/rss/markets"),
    ("Business Standard", "https://www.business-standard.com/rss/markets-106.rss"),
]

_last_screener_hit: dict[str, float] = {}
_MIN_INTERVAL_SECONDS = 3.0  # be polite to screener.in


async def fetch_rss_articles(ticker: str, company_name: str) -> list[dict]:
    """Pull each feed once, keep only entries mentioning this ticker/company name.
    Async fan-out across feeds; each feed itself is fetched once per ingest call
    (dedup against articles we've already stored happens later via content_hash)."""
    needles = {ticker.lower(), company_name.lower()}

    async def fetch_one(source: str, url: str) -> list[dict]:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(url)
                resp.raise_for_status()
            parsed = feedparser.parse(resp.text)
        except Exception:
            return []

        out = []
        for entry in parsed.entries:
            title = getattr(entry, "title", "")
            summary = getattr(entry, "summary", "")
            haystack = f"{title} {summary}".lower()
            if not any(n in haystack for n in needles):
                continue
            published = None
            if getattr(entry, "published_parsed", None):
                published = dt.datetime(*entry.published_parsed[:6], tzinfo=dt.timezone.utc)
            out.append({
                "url": entry.link,
                "title": title,
                "text": BeautifulSoup(summary, "lxml").get_text(" ", strip=True) or title,
                "source": source,
                "published_at": published,
            })
        return out

    results = await asyncio.gather(*(fetch_one(s, u) for s, u in RSS_FEEDS))
    return [a for group in results for a in group]


@retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(3))
async def fetch_screener_fundamentals(slug: str) -> dict | None:
    last = _last_screener_hit.get(slug, 0)
    wait = _MIN_INTERVAL_SECONDS - (asyncio.get_event_loop().time() - last)
    if wait > 0:
        await asyncio.sleep(wait)
    _last_screener_hit[slug] = asyncio.get_event_loop().time()

    url = f"https://www.screener.in/company/{slug}/consolidated/"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SentellentAnalyst/1.0; respectful-bot)"}
    try:
        async with httpx.AsyncClient(timeout=10, headers=headers) as client:
            resp = await client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
    except Exception:
        return None

    soup = BeautifulSoup(resp.text, "lxml")
    data = {}
    for li in soup.select("#top-ratios li"):
        name_el = li.select_one(".name")
        value_el = li.select_one(".value")
        if name_el and value_el:
            data[name_el.get_text(strip=True)] = value_el.get_text(strip=True)

    # normalize a few known fields the agent relies on; keep raw dict too
    return {
        "raw": data,
        "market_cap_inr_cr": _num(data.get("Market Cap")),
        "pe": _num(data.get("Stock P/E")),
        "roe_pct": _num(data.get("ROE")),
        "debt_to_equity": _num(data.get("Debt to equity") or data.get("Debt")),
        "dividend_yield_pct": _num(data.get("Dividend Yield")),
    }


def _num(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return float("".join(c for c in s if c.isdigit() or c in ".-"))
    except ValueError:
        return None
