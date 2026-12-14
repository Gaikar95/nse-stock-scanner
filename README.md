# NSE Stock Scanner — Analysis Modules

Technical analysis, support zone detection, news sentiment scoring, and stock recommendation engine for NSE (National Stock Exchange of India) stocks.

Ported from [angelflask](https://github.com/gauravsalwatkar/angelflask) and adapted to work with an Upstox-based SQLite candle store instead of the original Angel One + PostgreSQL setup.

## Features

| Module | What it does |
|--------|-------------|
| **signals** | 11 vectorized buy-signal techniques (momentum leaders, 52-week breakout, volume breakout, pullback in uptrend, golden cross, EMA crossover, MACD bullish, RSI reversal, Bollinger bounce, reversal candles, engulfing at support) with composite weighted scoring |
| **support_zones** | DBSCAN-clustered swing-low support zones with touch count, bounce strength, and volume factor |
| **news** | Google News RSS headlines scored by Claude API (tool_use) — market mood + per-stock sentiment (-1 to +1) with buy/watch/avoid verdicts |
| **recommend** | Combines all three into ranked recommendations with plain-language reasons |
| **data** | Loads daily candles from SQLite into pandas DataFrames |

## Requirements

- Python 3.12+
- SQLite database with `candles` and `instruments` tables (from the NSE setup scanner)
- `ANTHROPIC_API_KEY` environment variable (only for the news sentiment feature)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

These modules are designed to work with the [NSE setup scanner](https://github.com/Gaikar95/nse-stock-scanner)'s SQLite candle store (`data/scanner.db`).

### CLI Commands (when integrated with the scanner)

```bash
# Run all 11 signal techniques on daily candles
python -m scanner signals --limit 10

# Find support zones for a specific stock
python -m scanner support-zones RELIANCE

# Claude-scored news sentiment (needs ANTHROPIC_API_KEY)
python -m scanner news-scan --symbols TCS,INFY,RELIANCE

# Full recommendation: technicals + support + news
python -m scanner recommend --limit 10

# Without news (no API cost)
python -m scanner recommend --no-news --limit 5
```

### As a library

```python
from scanner.analysis.signals import scan_all, get_snapshot, universe, top_picks
from scanner.analysis.support_zones import find_support_zones
from scanner.analysis.news import scan as news_scan
from scanner.analysis.recommend import recommend

# Full signal scan
result = scan_all(limit=10)
print(f"Top picks: {result['top_picks']['count']}")

# Support zones for a symbol
from scanner.analysis.data import load_daily_candles
df = load_daily_candles()
zones = find_support_zones(df[df["symbol"] == "RELIANCE"])

# Full recommendation with news
recs = recommend(limit=10, with_news=True)
```

## Signal Techniques

| Technique | Description | Weight |
|-----------|-------------|--------|
| momentum_leaders | Top 15% relative strength (1/3/6-month) in confirmed uptrend | 2.0 |
| breakout_52w | Close above 252-session high on >= 1.5x volume | 2.0 |
| volume_breakout | 20-day breakout on >= 2x volume, bullish close | 1.5 |
| pullback_uptrend | Uptrend dip to 20-EMA, RSI 40-60, bounce | 1.5 |
| golden_cross | SMA50 crossed above SMA200 within 5 sessions | 1.5 |
| engulfing_support | Bullish engulfing at support with >= 2 touches | 1.5 |
| ema_crossover | EMA20 crossed above EMA50 within 3 sessions | 1.0 |
| macd_bullish | MACD crossed above signal within 3 sessions | 1.0 |
| rsi_reversal | RSI climbed back above 30, still below 50 | 1.0 |
| bollinger_bounce | Dipped below lower band, back inside on bullish candle | 1.0 |
| reversal_candles | Hammer, engulfing or morning star after 3%+ fall | 1.0 |

## Credits

- Original analysis code from [angelflask](https://github.com/gauravsalwatkar/angelflask) by Gaurav Salwatkar
- Adapted for Upstox + SQLite by Rahul Gaikar

## Disclaimer

These are mechanical technical screens, not investment advice. Past signals do not guarantee future results. No order execution code is included — this is analysis and paper trading only.
