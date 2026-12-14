"""Load candles from the scanner's SQLite store into pandas DataFrames."""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
DB_PATH = Path("data/scanner.db")
LOOKBACK_DAYS = 420


def _connect(path: Path | None = None) -> sqlite3.Connection:
    p = path or DB_PATH
    return sqlite3.connect(str(p), timeout=5)


def load_daily_candles(
    *,
    lookback_days: int = LOOKBACK_DAYS,
    as_of: date | None = None,
    db: Path | None = None,
) -> pd.DataFrame:
    """Load daily candles for all instruments in the universe, sorted by (symbol, date).

    Returns columns: symbol, instrument_key, date, open, high, low, close, volume.
    """
    conn = _connect(db)
    try:
        end = as_of or datetime.now(tz=IST).date()
        start = end - timedelta(days=lookback_days)
        start_ts = int(
            datetime.combine(start, datetime.min.time(), tzinfo=IST).timestamp()
        )
        end_ts = int(
            datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=IST).timestamp()
        )

        df = pd.read_sql_query(
            """
            SELECT i.trading_symbol AS symbol, c.instrument_key,
                   c.ts, c.open, c.high, c.low, c.close, c.volume
            FROM candles c
            JOIN instruments i ON i.instrument_key = c.instrument_key
            WHERE c.timeframe = '1d' AND c.ts >= ? AND c.ts < ?
            ORDER BY i.trading_symbol, c.ts
            """,
            conn,
            params=(start_ts, end_ts),
        )
    finally:
        conn.close()

    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(IST).dt.date
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop(columns=["ts"]).drop_duplicates(["symbol", "date"], keep="last")
    return df.reset_index(drop=True)


def universe_symbols(db: Path | None = None) -> list[dict]:
    """Return [{symbol, instrument_key, name}] for the latest universe snapshot."""
    conn = _connect(db)
    try:
        rows = conn.execute(
            """
            SELECT DISTINCT i.trading_symbol, i.instrument_key, i.name
            FROM universe_snapshot u
            JOIN instruments i USING (instrument_key)
            WHERE u.as_of_date = (SELECT MAX(as_of_date) FROM universe_snapshot)
            ORDER BY i.trading_symbol
            """
        ).fetchall()
    finally:
        conn.close()
    return [{"symbol": r[0], "instrument_key": r[1], "name": r[2]} for r in rows]
