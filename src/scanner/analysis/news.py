"""News sentiment: Google News headlines scored by Claude.

Ported from angelflask/stocks/services/news.py. Headlines are not verified
facts and scores are an opinion, not investment advice.

Needs ANTHROPIC_API_KEY in the environment or .env file.
"""
from __future__ import annotations

import email.utils
import logging
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import requests

logger = logging.getLogger(__name__)

GOOGLE_NEWS_SEARCH = "https://news.google.com/rss/search"
GOOGLE_NEWS_TOPIC = "https://news.google.com/rss/headlines/section/topic/{topic}"
EDITIONS = {
    "IN": {"hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
    "US": {"hl": "en-US", "gl": "US", "ceid": "US:en"},
}

WORLD_TOPICS = [("BUSINESS", "IN"), ("BUSINESS", "US"), ("WORLD", "US")]
WORLD_QUERIES = [
    "Sensex Nifty market", "crude oil price", "Federal Reserve interest rates",
    "rupee dollar", "FII flows India", "RBI policy", "China economy",
    "tariffs trade war", "Wall Street stocks",
]
WORLD_HEADLINES = 60
STOCK_HEADLINES = 8
NEWS_DAYS = 7
BULLISH_NEWS = 0.2
BEARISH_NEWS = -0.3
HTTP_TIMEOUT = 15
USER_AGENT = "Mozilla/5.0 (stock-screener news reader)"
MODEL = "claude-sonnet-4-20250514"


class NewsConfigError(RuntimeError):
    pass


# ---------------------------------------------------------------- headlines

def _parse_feed(xml_text: str, limit: int) -> list[dict]:
    items = []
    for item in ET.fromstring(xml_text).iter("item"):
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        published = item.findtext("pubDate")
        try:
            dt = email.utils.parsedate_to_datetime(published)
            published = dt.astimezone(UTC).isoformat()
        except (TypeError, ValueError):
            pass
        items.append({
            "title": title, "source": source,
            "published": published, "link": item.findtext("link"),
        })
        if len(items) >= limit:
            break
    return items


def _get_feed(url: str, params: dict, limit: int) -> list[dict]:
    try:
        resp = requests.get(
            url, params=params, timeout=HTTP_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )
        resp.raise_for_status()
        return _parse_feed(resp.text, limit)
    except (requests.RequestException, ET.ParseError) as exc:
        logger.warning("News feed failed (%s %s): %s", url, params.get("q", ""), exc)
        return []


def search_headlines(
    query: str, *, days: int = NEWS_DAYS,
    limit: int = STOCK_HEADLINES, edition: str = "IN",
):
    return _get_feed(GOOGLE_NEWS_SEARCH, {"q": f"{query} when:{days}d", **EDITIONS[edition]}, limit)


def _dedupe(items: list[dict], limit: int) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for item in sorted(items, key=lambda i: i.get("published") or "", reverse=True):
        key = re.sub(r"\W+", " ", item["title"].lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:limit]


def world_headlines(pool: ThreadPoolExecutor) -> list[dict]:
    jobs = [
        pool.submit(_get_feed, GOOGLE_NEWS_TOPIC.format(topic=t), EDITIONS[ed], 20)
        for t, ed in WORLD_TOPICS
    ]
    for q in WORLD_QUERIES:
        ed = "US" if "Wall" in q or "Fed" in q else "IN"
        jobs.append(pool.submit(search_headlines, q, days=2, limit=6, edition=ed))
    return _dedupe(
        [item for job in jobs for item in job.result()], WORLD_HEADLINES,
    )


def fetch_all_headlines(
    stocks: list[dict],
) -> tuple[list[dict], dict[str, list[dict]]]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        stock_jobs = {
            s["symbol"]: pool.submit(
                search_headlines,
                f'"{s["name"]}" (share OR stock OR shares OR NSE OR BSE)',
            )
            for s in stocks
        }
        world = world_headlines(pool)
        per_stock = {
            symbol: _dedupe(job.result(), STOCK_HEADLINES)
            for symbol, job in stock_jobs.items()
        }
    return world, per_stock


# ---------------------------------------------------------------- Claude analysis

ANALYSIS_TOOL = {
    "name": "report_news_analysis",
    "description": "Report the news sentiment for the market and for each stock.",
    "input_schema": {
        "type": "object",
        "properties": {
            "market": {
                "type": "object",
                "properties": {
                    "mood": {"type": "number", "description": "-1 very bearish .. +1 very bullish for Indian equities"},  # noqa: E501
                    "summary": {"type": "string", "description": "2-3 sentences on what world news means for Indian stocks"},  # noqa: E501
                    "themes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "theme": {"type": "string"},
                                "impact": {"type": "string", "enum": ["bullish", "bearish", "mixed"]},  # noqa: E501
                                "sectors": {"type": "array", "items": {"type": "string"}},
                                "headline": {"type": "integer"},
                            },
                            "required": ["theme", "impact", "sectors", "headline"],
                        },
                    },
                },
                "required": ["mood", "summary", "themes"],
            },
            "stocks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string"},
                        "sector": {"type": "string"},
                        "news_score": {"type": "number"},
                        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                        "relevant_headlines": {"type": "integer"},
                        "world_impact": {"type": "string"},
                        "reasons": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                        "key_headline": {"type": "string"},
                    },
                    "required": [
                        "symbol", "sector", "news_score", "confidence",
                        "relevant_headlines", "world_impact", "reasons",
                        "key_headline",
                    ],
                },
            },
        },
        "required": ["market", "stocks"],
    },
}

SYSTEM_PROMPT = """\
You are an equity analyst covering Indian stocks (NSE/BSE). You judge NEWS only, not charts. \
You are given world/market headlines (W#) and, per stock, recent headlines found by a news search.

Rules:
- Use only the headlines given. Do not invent events, numbers or dates.
- News searches are noisy: a headline that is not clearly about the company (same word, different \
company, generic market lists) must be ignored and not counted in relevant_headlines.
- Score company news (results, orders, upgrades/downgrades, regulation, fraud, \
management, deals) and the effect of world themes on the company's sector \
(e.g. lower crude helps paints/airlines/OMCs, hurts upstream oil; a weaker \
rupee helps IT/pharma exporters; US rate cuts help FII flows and banks).
- news_score: -1 strongly negative .. 0 neutral/no relevant news .. +1 \
strongly positive. With no relevant company news, stay within -0.3..+0.3 \
based only on sector/world effects and use low confidence.
- Reasons are short and concrete, citing the headline they come from.
- Report every stock you are given, using its symbol exactly as written."""


def _get_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise NewsConfigError("Set ANTHROPIC_API_KEY in .env to enable news analysis.")
    return key


def _build_prompt(world: list[dict], per_stock: dict, stocks: list[dict]) -> str:
    lines = ["WORLD / MARKET HEADLINES"]
    lines += [f"W{i}. [{h['source']}] {h['title']}" for i, h in enumerate(world)] or ["(none)"]
    for s in stocks:
        lines.append(f"\nSTOCK {s['symbol']} (NSE, company: {s['name']})")
        heads = per_stock.get(s["symbol"], [])
        head_lines = [
            f"- [{h['source']}, {(h['published'] or '')[:10]}] {h['title']}"
            for h in heads
        ]
        lines += head_lines or ["- (no headlines found)"]
    return "\n".join(lines)


def analyse(world: list[dict], per_stock: dict, stocks: list[dict]) -> tuple[dict, dict]:
    import anthropic

    client = anthropic.Anthropic(api_key=_get_api_key(), timeout=180, max_retries=2)
    response = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM_PROMPT,
        tools=[ANALYSIS_TOOL],
        tool_choice={"type": "tool", "name": ANALYSIS_TOOL["name"]},
        messages=[{"role": "user", "content": _build_prompt(world, per_stock, stocks)}],
    )
    block = next(b for b in response.content if b.type == "tool_use")
    usage = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
    return block.input, usage


# ---------------------------------------------------------------- public API

VERDICT_ORDER = {"buy": 0, "watch": 1, "avoid": 2}


def _verdict(news_score: float, has_technical: bool) -> str:
    if news_score <= BEARISH_NEWS:
        return "avoid"
    if has_technical and news_score >= BULLISH_NEWS:
        return "buy"
    return "watch"


def scan(stocks: list[dict]) -> dict:
    """Run the full news scan on a list of {symbol, name, ...} dicts.

    Each stock dict should have at least: symbol, name, and optionally
    close, stop_loss, target, signal_count, signals.

    Returns the full analysis result.
    """
    _get_api_key()
    world, per_stock = fetch_all_headlines(stocks)
    analysis, usage = analyse(world, per_stock, stocks)

    by_symbol = {a["symbol"].upper(): a for a in analysis.get("stocks", [])}
    rows = []
    for s in stocks:
        a = by_symbol.get(s["symbol"].upper(), {})
        score = max(-1.0, min(1.0, float(a.get("news_score", 0) or 0)))
        has_technical = s.get("signal_count", 0) >= 2
        rows.append({
            "symbol": s["symbol"],
            "verdict": _verdict(score, has_technical),
            "news_score": round(score, 2),
            "confidence": a.get("confidence", "low"),
            "close": s.get("close"),
            "target": s.get("target"),
            "stop_loss": s.get("stop_loss"),
            "sector": a.get("sector", ""),
            "reasons": a.get("reasons", []),
            "world_impact": a.get("world_impact", ""),
            "key_headline": a.get("key_headline", ""),
            "relevant_headlines": a.get("relevant_headlines", 0),
            "headlines_found": len(per_stock.get(s["symbol"], [])),
            "technical_signals": s.get("signals", []),
        })
    rows.sort(key=lambda r: (VERDICT_ORDER[r["verdict"]], -r["news_score"]))

    market = analysis.get("market", {})
    for theme in market.get("themes", []):
        i = theme.get("headline")
        theme["source"] = world[i] if isinstance(i, int) and 0 <= i < len(world) else None

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "usage": usage,
        "count": len(rows),
        "market": market,
        "results": rows,
        "world_headlines": world,
        "stock_headlines": per_stock,
        "rules": {
            "buy": f"technical signal and news score >= {BULLISH_NEWS}",
            "avoid": f"news score <= {BEARISH_NEWS}, whatever the chart says",
            "watch": "everything else",
        },
    }
