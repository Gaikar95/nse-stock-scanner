"""Buy-signal techniques on daily candles, vectorised with pandas.

Ported from angelflask/stocks/analysis/signals.py. Adapted from PostgreSQL
COPY to the scanner's SQLite candle store.

Each technique is a filter + ranking over a one-row-per-symbol indicator
snapshot. ``top_picks`` combines them into a weighted score. These are
mechanical technical screens, not investment advice.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scanner.analysis.data import load_daily_candles

logger = logging.getLogger(__name__)

MIN_BARS = 60
STALE_DAYS = 5
SWING_ORDER = 5
SUPPORT_ATR = 0.5
MIN_TOUCHES = 2
BARS_52W = 252


# ---------------------------------------------------------------- windows

class _Windows:
    """Per-symbol window operations on a frame sorted by (symbol, date)."""

    def __init__(self, df: pd.DataFrame) -> None:
        grouped = df.groupby("symbol", observed=True, sort=False)
        self.keys = df["symbol"]
        self.pos = grouped.cumcount().to_numpy()
        self.size = grouped["close"].transform("size").to_numpy()

    def shift(self, s, n=1):
        return s.shift(n).where(self.pos >= n)

    def rolling(self, s, window, how="mean", **kwargs):
        return getattr(s.rolling(window), how)(**kwargs).where(self.pos >= window - 1)

    def rolling_std(self, s, window):
        out = s.groupby(self.keys, observed=True, sort=False).rolling(window).std(ddof=0)
        return out.droplevel(0).reindex(s.index)

    def ewm(self, s, *, span=None, alpha=None, min_periods=0):
        out = (
            s.groupby(self.keys, observed=True, sort=False)
            .ewm(span=span, alpha=alpha, adjust=False, min_periods=min_periods)
            .mean()
        )
        return out.droplevel(0).reindex(s.index)

    def crossed_above(self, a, b, within):
        prev_b = self.shift(b) if isinstance(b, pd.Series) else b
        cross = ((a > b) & (self.shift(a) <= prev_b)).astype(float)
        return self.rolling(cross, within, "max") == 1


# ---------------------------------------------------------------- swing lows for support

def _swing_lows(w, low, order=SWING_ORDER):
    pivot = w.shift(low, order)
    left = w.shift(w.rolling(low, order, "min"), order + 1)
    right = w.rolling(low, order, "min")
    return pivot.where((pivot < left) & (pivot < right))


def _add_support(snap, df, swing_low, l1):
    found = swing_low.notna().to_numpy()
    pivots = pd.DataFrame({
        "symbol": df["symbol"].to_numpy()[found].astype(str),
        "level": swing_low.to_numpy()[found],
    })
    pattern_low = np.fmin(snap["low"].to_numpy(), l1)
    base = pd.DataFrame({
        "symbol": snap["symbol"],
        "pattern_low": pattern_low,
        "tol": SUPPORT_ATR * snap["atr14"],
    })
    near = pivots.merge(base, on="symbol")
    near = near[(near["level"] - near["pattern_low"]).abs() <= near["tol"]]
    zones = near.groupby("symbol").agg(
        support_touches=("level", "size"), support_level=("level", "mean")
    )
    touches = snap["symbol"].map(zones["support_touches"]).fillna(0).astype(int)
    snap["support_touches"] = touches.to_numpy()
    snap["support_level"] = snap["symbol"].map(zones["support_level"]).to_numpy()
    snap["pct_above_support"] = (snap["close"] / snap["support_level"] - 1) * 100


# ---------------------------------------------------------------- indicators

def _build_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Compute indicators on all candles and return one row per symbol."""
    w = _Windows(df)
    o, h, lo, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    prev_c = w.shift(c)

    sma20 = w.rolling(c, 20)
    sma50 = w.rolling(c, 50)
    sma200 = w.rolling(c, 200)
    ema20 = w.ewm(c, span=20, min_periods=20)
    ema50 = w.ewm(c, span=50, min_periods=50)

    macd = w.ewm(c, span=12, min_periods=26) - w.ewm(c, span=26, min_periods=26)
    macd_signal = w.ewm(macd, span=9, min_periods=9)

    delta = c - prev_c
    avg_gain = w.ewm(delta.clip(lower=0), alpha=1 / 14, min_periods=14)
    avg_loss = w.ewm((-delta).clip(lower=0), alpha=1 / 14, min_periods=14)
    rsi14 = 100 - 100 / (1 + avg_gain / avg_loss)

    std20 = w.rolling_std(c, 20)
    bb_lower = sma20 - 2 * std20

    true_range = pd.concat(
        [h - lo, (h - prev_c).abs(), (lo - prev_c).abs()], axis=1,
    ).max(axis=1)
    atr14 = w.ewm(true_range, alpha=1 / 14, min_periods=14)

    vol_avg20_prev = w.shift(w.rolling(v, 20))
    full = {
        "open": o, "high": h, "low": lo, "close": c, "volume": v,
        "sma20": sma20, "sma50": sma50, "sma200": sma200, "ema20": ema20, "ema50": ema50,
        "macd": macd, "macd_signal": macd_signal, "macd_hist": macd - macd_signal,
        "rsi14": rsi14, "bb_lower": bb_lower, "bb_mid": sma20, "atr14": atr14,
        "volume_ratio": v / vol_avg20_prev,
        "avg_turnover": w.rolling(c * v, 20),
        "high_20_prev": w.shift(w.rolling(h, 20, "max")),
        "high_52w_prev": w.shift(w.rolling(h, BARS_52W, "max")),
        "ret21": c / w.shift(c, 21) - 1,
        "ret63": c / w.shift(c, 63) - 1,
        "ret126": c / w.shift(c, 126) - 1,
        "ret5_prev": prev_c / w.shift(c, 6) - 1,
        "golden_cross": w.crossed_above(sma50, sma200, 5),
        "ema_cross": w.crossed_above(ema20, ema50, 3),
        "macd_cross": w.crossed_above(macd, macd_signal, 3),
        "rsi_cross30": w.crossed_above(rsi14, 30, 3),
        "bb_dip": w.rolling(w.shift((c < bb_lower).astype(float)), 3, "max") == 1,
    }
    swing_low = _swing_lows(w, lo)

    last = np.flatnonzero(w.pos == w.size - 1)
    last_pos = w.pos[last]

    def prior(series, k):
        values = series.to_numpy()[np.maximum(last - k, 0)]
        return np.where(last_pos >= k, values, np.nan)

    snap = pd.DataFrame({name: s.to_numpy()[last] for name, s in full.items()})
    snap.insert(0, "symbol", df["symbol"].to_numpy()[last].astype(str))
    snap.insert(1, "instrument_key", df["instrument_key"].to_numpy()[last].astype(str))
    snap.insert(2, "date", df["date"].to_numpy()[last])
    snap["bars"] = last_pos + 1

    o1, _h1, l1, c1 = (prior(df[k], 1) for k in ("open", "high", "low", "close"))
    o2, h2, l2, c2 = (prior(df[k], 2) for k in ("open", "high", "low", "close"))
    _add_derived(snap, o1, c1, o2, h2, l2, c2)
    _add_support(snap, df, swing_low, l1)
    return snap


def _add_derived(s, o1, c1, o2, h2, l2, c2):
    o, h, lo, c = s["open"], s["high"], s["low"], s["close"]
    s["change_pct"] = (c / c1 - 1) * 100
    s["high_52w"] = np.fmax(s["high_52w_prev"], h)
    s["pct_from_52w_high"] = (c / s["high_52w"] - 1) * 100
    s["close_location"] = np.where(h > lo, (c - lo) / (h - lo), 0.5)
    s["upside_to_mid_pct"] = (s["bb_mid"] / c - 1) * 100
    s["trend_strength_pct"] = (s["sma50"] / s["sma200"] - 1) * 100
    s["stop_loss"] = c - 2 * s["atr14"]
    s["target"] = c + 3 * s["atr14"]
    for n in (21, 63, 126):
        s[f"ret{n}_pct"] = s[f"ret{n}"] * 100

    body, rng = (c - o).abs(), h - lo
    body1, body2, rng2 = np.abs(c1 - o1), np.abs(c2 - o2), h2 - l2
    lower_shadow = np.minimum(o, c) - lo
    upper_shadow = h - np.maximum(o, c)
    downtrend = s["ret5_prev"] < -0.03

    hammer = (
        downtrend & (rng > 0) & (lower_shadow >= 2 * body)
        & (upper_shadow <= 0.25 * rng)
    )
    s["engulfing"] = (c1 < o1) & (c > o) & (c > o1) & (o < c1)
    engulfing = downtrend & s["engulfing"]
    morning_star = (
        downtrend & (c2 < o2) & (body2 >= 0.6 * rng2) & (body1 <= 0.3 * body2)
        & (c > o) & (c > (o2 + c2) / 2)
    )
    s["pattern"] = np.select(
        [morning_star, engulfing, hammer],
        ["morning star", "bullish engulfing", "hammer"],
        default="",
    )


# ---------------------------------------------------------------- techniques

@dataclass(frozen=True)
class Technique:
    name: str
    title: str
    description: str
    condition: Callable[[pd.DataFrame], pd.Series]
    score: Callable[[pd.DataFrame], pd.Series]
    weight: float = 1.0


TECHNIQUES: dict[str, Technique] = {t.name: t for t in [
    Technique(
        "momentum_leaders", "Momentum leaders",
        "Top 15% relative strength (1/3/6-month) in a confirmed uptrend.",
        condition=lambda s: (s.rs_score >= 85) & (s.close > s.sma50) & (s.sma50 > s.sma200)
        & (s.pct_from_52w_high >= -15) & (s.rsi14 < 80),
        score=lambda s: s.rs_score,
        weight=2,
    ),
    Technique(
        "breakout_52w", "52-week high breakout",
        "Close above the previous 252-session high on >= 1.5x average volume.",
        condition=lambda s: (s.close > s.high_52w_prev) & (s.volume_ratio >= 1.5),
        score=lambda s: s.volume_ratio,
        weight=2,
    ),
    Technique(
        "volume_breakout", "20-day breakout on volume",
        "Bullish close above the 20-day high on >= 2x volume, top quarter of range.",
        condition=lambda s: (s.close > s.high_20_prev) & (s.volume_ratio >= 2) & (s.close > s.open)
        & (s.close_location >= 0.75),
        score=lambda s: s.volume_ratio,
        weight=1.5,
    ),
    Technique(
        "pullback_uptrend", "Pullback in uptrend",
        "Uptrend dip to 20-EMA and close back above, RSI 40-60.",
        condition=lambda s: (s.sma50 > s.sma200) & (s.close > s.sma50) & (s.low <= s.ema20)
        & (s.close > s.ema20) & (s.close > s.open) & s.rsi14.between(40, 60),
        score=lambda s: s.trend_strength_pct,
        weight=1.5,
    ),
    Technique(
        "golden_cross", "Golden cross",
        "SMA50 crossed above SMA200 within 5 sessions, price above SMA50.",
        condition=lambda s: s.golden_cross & (s.close > s.sma50),
        score=lambda s: s.volume_ratio,
        weight=1.5,
    ),
    Technique(
        "ema_crossover", "EMA 20/50 crossover",
        "EMA20 crossed above EMA50 within 3 sessions, price above EMA20.",
        condition=lambda s: s.ema_cross & (s.close > s.ema20),
        score=lambda s: s.volume_ratio,
    ),
    Technique(
        "macd_bullish", "MACD bullish crossover",
        "MACD crossed above signal within 3 sessions.",
        condition=lambda s: s.macd_cross & (s.macd_hist > 0),
        score=lambda s: (s.macd < 0).astype(float) + s.macd_hist / s.atr14,
    ),
    Technique(
        "rsi_reversal", "RSI oversold reversal",
        "RSI climbed back above 30 within 3 sessions and is still below 50.",
        condition=lambda s: s.rsi_cross30 & (s.rsi14 < 50),
        score=lambda s: s.volume_ratio,
    ),
    Technique(
        "bollinger_bounce", "Bollinger band bounce",
        "Dipped below lower band in the last 3 sessions, back inside on a bullish candle.",
        condition=lambda s: s.bb_dip & (s.close > s.bb_lower) & (s.close > s.open),
        score=lambda s: s.upside_to_mid_pct,
    ),
    Technique(
        "reversal_candles", "Bullish reversal candles",
        "Hammer, engulfing or morning star after a 3%+ fall.",
        condition=lambda s: s.pattern != "",
        score=lambda s: s.volume_ratio,
    ),
    Technique(
        "engulfing_support", "Bullish engulfing at support",
        "Engulfing at a support level with >= 2 earlier touches.",
        condition=lambda s: (
            s.engulfing & (s.support_touches >= MIN_TOUCHES)
            & (s.close > s.support_level)
        ),
        score=lambda s: s.support_touches + s.volume_ratio,
        weight=1.5,
    ),
]}


# ---------------------------------------------------------------- public API

def _clean(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 2) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).date().isoformat()
    return value


def _matches(technique: Technique, s: pd.DataFrame) -> pd.Series:
    return technique.condition(s).fillna(False).astype(bool)


def get_snapshot(*, as_of=None) -> pd.DataFrame:
    """Full indicator snapshot of every symbol's last daily candle."""
    df = load_daily_candles(as_of=as_of)
    if df.empty:
        raise ValueError("No daily candles found")
    return _build_snapshot(df)


def universe(snap: pd.DataFrame, *, min_price: float = 20, min_avg_turnover: float = 5_000_000):
    """Filter to fresh, liquid symbols with enough history. Adds relative strength."""
    as_of = snap["date"].max()
    s = snap[
        (snap["date"] >= as_of - pd.Timedelta(days=STALE_DAYS))
        & (snap["bars"] >= MIN_BARS)
        & (snap["close"] >= min_price)
        & (snap["avg_turnover"] >= min_avg_turnover)
    ].copy()
    ranks = s[["ret21", "ret63", "ret126"]].rank(pct=True)
    s["rs_score"] = ranks.mean(axis=1, skipna=False) * 100
    return s, as_of


def run_technique(name: str, snap: pd.DataFrame, *, limit: int = 20) -> dict:
    """Run one technique on a filtered universe snapshot."""
    technique = TECHNIQUES[name]
    hits = snap[_matches(technique, snap)].copy()
    hits["score"] = technique.score(hits)
    hits = hits.sort_values("score", ascending=False, na_position="last").head(limit)
    return {
        "technique": name,
        "title": technique.title,
        "description": technique.description,
        "count": len(hits),
        "results": hits.to_dict("records"),
    }


def top_picks(snap: pd.DataFrame, *, min_signals: int = 2, limit: int = 10) -> dict:
    """Stocks where multiple techniques agree, ranked by weighted score."""
    fired = pd.DataFrame(
        {name: _matches(t, snap) for name, t in TECHNIQUES.items()},
        index=snap.index,
    )
    weights = pd.Series({name: t.weight for name, t in TECHNIQUES.items()})
    score = (
        fired.mul(weights).sum(axis=1)
        + (snap["close"] > snap["sma200"]) * 1.0
        + (snap["volume_ratio"] >= 1.5) * 0.5
        - (snap["rsi14"] > 75) * 1.5
    )
    signal_count = fired.sum(axis=1)
    signal_names = fired.apply(lambda row: [n for n, hit in row.items() if hit], axis=1)

    picks = snap.assign(_score=score, signal_count=signal_count, signals=signal_names)
    picks = picks[picks["signal_count"] >= min_signals].sort_values(
        ["_score", "volume_ratio"], ascending=False, na_position="last"
    ).head(limit)

    return {
        "count": len(picks),
        "results": [
            {
                "symbol": r["symbol"],
                "instrument_key": r["instrument_key"],
                "close": _clean(r["close"]),
                "change_pct": _clean(r.get("change_pct")),
                "rsi14": _clean(r.get("rsi14")),
                "volume_ratio": _clean(r.get("volume_ratio")),
                "stop_loss": _clean(r.get("stop_loss")),
                "target": _clean(r.get("target")),
                "score": _clean(r["_score"]),
                "signal_count": int(r["signal_count"]),
                "signals": r["signals"],
            }
            for _, r in picks.iterrows()
        ],
    }


def scan_all(*, min_price: float = 20, min_avg_turnover: float = 5_000_000, limit: int = 20):
    """Run all techniques and return top picks. Main entry point for CLI."""
    snap = get_snapshot()
    s, as_of = universe(snap, min_price=min_price, min_avg_turnover=min_avg_turnover)
    results = {
        "as_of": _clean(as_of),
        "universe_size": len(s),
        "techniques": {},
        "top_picks": top_picks(s, limit=limit),
    }
    for name, technique in TECHNIQUES.items():
        hits = s[_matches(technique, s)]
        results["techniques"][name] = {
            "title": technique.title,
            "count": len(hits),
            "weight": technique.weight,
        }
    return results
