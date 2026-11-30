"""Live news from RSS feeds (no key needed) and optional NewsAPI, with a clearly labelled demo fallback."""
import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
DEMO_FILE = ROOT / "data" / "demo_news.json"
TIMEOUT = 6
HEADERS = {"User-Agent": "TrendPulseAI/1.0 (educational project)"}
ATOM = "{http://www.w3.org/2005/Atom}"
RSS_FEEDS = [
    ("BBC Technology", "Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("BBC Science", "Science", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("BBC Business", "Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("BBC World", "World News", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("The Verge", "Technology", "https://www.theverge.com/rss/index.xml"),
    ("TechCrunch AI", "Artificial Intelligence", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("Ars Technica Security", "Cybersecurity", "https://feeds.arstechnica.com/arstechnica/security"),
]
NEWSAPI_URL = "https://newsapi.org/v2/everything"
NEWSAPI_QUERY = "artificial intelligence OR cybersecurity OR technology OR science OR startup"


def _clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "").replace("[", "(").replace("]", ")")
    return re.sub(r"\s+", " ", text).strip()


def _parse_date(value):
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _article(title, desc, url, source, published, category, mode):
    title, desc = _clean(title), _clean(desc)
    return {
        "title": title,
        "description": desc,
        "url": url or "",
        "source": source,
        "published": published or datetime.now(timezone.utc),
        "category": category,
        "text": f"{title}. {title}. {desc}",  # title is repeated to give it more weight
        "mode": mode,
    }


def _field(item, *names):
    """Return the first non-empty text or href among candidate tags (supports RSS and Atom)."""
    for name in names:
        el = item.find(name)
        if el is not None:
            value = (el.text or "").strip() or el.get("href") or ""
            if value:
                return value
    return ""


def fetch_rss(source, category, url):
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    items = root.findall(".//item") or root.findall(f".//{ATOM}entry")
    articles = []
    for item in items[:15]:
        title = _field(item, "title", ATOM + "title")
        if not title:
            continue
        articles.append(_article(
            title,
            _field(item, "description", "summary", ATOM + "summary", ATOM + "content"),
            _field(item, "link", ATOM + "link"),
            source,
            _parse_date(_field(item, "pubDate", ATOM + "published", ATOM + "updated")),
            category,
            "LIVE",
        ))
    return articles


def fetch_newsapi(api_key):
    resp = requests.get(
        NEWSAPI_URL,
        params={"q": NEWSAPI_QUERY, "language": "en", "sortBy": "publishedAt", "pageSize": 30},
        headers={**HEADERS, "X-Api-Key": api_key},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    articles = []
    for a in resp.json().get("articles", []):
        if not a.get("title") or a.get("title") == "[Removed]":
            continue
        articles.append(_article(
            a.get("title"), a.get("description"), a.get("url"),
            (a.get("source") or {}).get("name") or "NewsAPI",
            _parse_date(a.get("publishedAt")), "Technology", "LIVE",
        ))
    return articles


def load_demo():
    """Clearly labelled SAMPLE data. Timestamps are shifted to 'now' so recency scoring still works."""
    now = datetime.now(timezone.utc)
    items = json.loads(DEMO_FILE.read_text(encoding="utf-8"))
    return [
        _article(i["title"], i["description"], i["url"], i["source"],
                 now - timedelta(hours=i["hours_ago"]), i["category"], "DEMO")
        for i in items
    ]


def _dedupe(articles):
    seen, unique = set(), []
    for a in sorted(articles, key=lambda x: x["published"], reverse=True):
        key = (a["url"] or a["title"]).lower()
        if key not in seen:
            seen.add(key)
            unique.append(a)
    return unique


def get_articles(mode="auto", newsapi_key=""):
    """Return (articles, data_mode, errors). data_mode is LIVE, DEMO or UNAVAILABLE."""
    if mode == "demo":
        return load_demo(), "DEMO", []
    articles, errors = [], []
    for source, category, url in RSS_FEEDS:
        try:
            articles += fetch_rss(source, category, url)
        except Exception as exc:  # one broken feed must never crash the app
            log.warning("RSS failed for %s: %s", source, exc)
            errors.append(f"{source}: {type(exc).__name__}")
    if newsapi_key:
        try:
            articles += fetch_newsapi(newsapi_key)
        except Exception as exc:
            errors.append(f"NewsAPI: {type(exc).__name__}")
    articles = _dedupe(articles)
    if articles:
        return articles, "LIVE", errors
    if mode == "live":
        return [], "UNAVAILABLE", errors
    return load_demo(), "DEMO", errors
