"""Recommendation engine: combine technical signals with news sentiment.

Ported from angelflask/stocks/analysis/recommend.py. The final verdict is
the same code-driven rule: buy when both technicals and news agree,
avoid when news is clearly negative, watch otherwise. These are mechanical
screens, not investment advice.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime

from scanner.analysis import news, signals
from scanner.analysis.data import universe_symbols
from scanner.analysis.support_zones import find_support_zones

logger = logging.getLogger(__name__)

REASONS: dict[str, str] = {
    "momentum_leaders": "Among the top 15% by relative momentum (1/3/6-month), confirmed uptrend",
    "breakout_52w": "Broke the 52-week high on above-average volume",
    "volume_breakout": "Broke the 20-day high on 2x+ volume, closed in top 25% of range",
    "pullback_uptrend": "Dipped to 20-EMA in an uptrend and bounced, RSI neutral",
    "golden_cross": "50-day SMA just crossed above 200-day SMA",
    "ema_crossover": "20-day EMA crossed above 50-day EMA",
    "macd_bullish": "MACD crossed above its signal line",
    "rsi_reversal": "RSI climbed back from oversold territory (<30) and is below 50",
    "bollinger_bounce": "Bounced off the lower Bollinger band on a bullish candle",
    "reversal_candles": "Bullish reversal pattern (hammer/engulfing/morning star) after a decline",
    "engulfing_support": "Bullish engulfing candle right at a support zone with multiple touches",
}


def recommend(
    *,
    symbols: list[str] | None = None,
    limit: int = 15,
    with_news: bool = True,
    min_price: float = 20,
    min_avg_turnover: float = 5_000_000,
) -> dict:
    """Full recommendation scan: technicals, support zones, and optionally news.

    Returns a dict with market overview, stock results with verdicts, and metadata.
    """
    snap = signals.get_snapshot()
    filtered, as_of = signals.universe(snap, min_price=min_price, min_avg_turnover=min_avg_turnover)

    if symbols:
        symbols_upper = {s.upper() for s in symbols}
        filtered = filtered[filtered["symbol"].str.upper().isin(symbols_upper)]

    picks = signals.top_picks(filtered, limit=limit)
    stock_list = []

    from scanner.analysis.data import load_daily_candles

    all_candles = load_daily_candles()

    for pick in picks["results"]:
        support_info = []
        sym_candles = all_candles[all_candles["symbol"] == pick["symbol"]]
        if len(sym_candles) > 30:
            support_info = find_support_zones(sym_candles)[:3]

        stock_list.append({
            "symbol": pick["symbol"],
            "instrument_key": pick["instrument_key"],
            "name": pick["symbol"],
            "close": pick["close"],
            "stop_loss": pick["stop_loss"],
            "target": pick["target"],
            "score": pick["score"],
            "signal_count": pick["signal_count"],
            "signals": pick["signals"],
            "reasons": [REASONS.get(s, s) for s in pick["signals"]],
            "support_zones": support_info,
        })

    uni = universe_symbols()
    name_map = {u["symbol"]: u["name"] for u in uni}
    for s in stock_list:
        s["name"] = name_map.get(s["symbol"], s["symbol"])

    news_result = None
    if with_news and stock_list:
        try:
            news_result = news.scan(stock_list)
            by_symbol = {r["symbol"].upper(): r for r in news_result.get("results", [])}
            for s in stock_list:
                nr = by_symbol.get(s["symbol"].upper(), {})
                s["news_score"] = nr.get("news_score", 0)
                s["news_verdict"] = nr.get("verdict", "watch")
                s["news_reasons"] = nr.get("reasons", [])
                s["sector"] = nr.get("sector", "")
                s["key_headline"] = nr.get("key_headline", "")
        except Exception as exc:
            logger.warning("News scan failed, continuing without: %s", exc)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "as_of": signals._clean(as_of),
        "universe_size": len(filtered),
        "count": len(stock_list),
        "results": stock_list,
        "market": news_result.get("market") if news_result else None,
        "world_headlines": news_result.get("world_headlines") if news_result else None,
        "news_usage": news_result.get("usage") if news_result else None,
    }
