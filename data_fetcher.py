"""
Fetch BTC/USDT 1-minute kline data from Binance public API.

No API key required — uses the public /api/v3/klines endpoint.
Paginates automatically to handle large date ranges.
"""

import time
import requests
import pandas as pd

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
MAX_LIMIT = 1000  # Binance max per request


def fetch_klines(symbol="BTCUSDT", interval="1m", start_date="2025-05-01",
                 end_date="2026-04-02", pause=0.5):
    """
    Fetch historical kline (candlestick) data from Binance.

    Parameters
    ----------
    symbol : str
        Trading pair (default "BTCUSDT").
    interval : str
        Kline interval (default "1m" for 1-minute candles).
    start_date : str
        Start date in "YYYY-MM-DD" format.
    end_date : str
        End date in "YYYY-MM-DD" format.
    pause : float
        Seconds to wait between API requests to respect rate limits.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with columns: open_time, open, high, low, close, volume,
        close_time, quote_volume, trades, taker_buy_base, taker_buy_quote.
    """
    start_ms = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_date, tz="UTC").timestamp() * 1000)

    all_klines = []
    current_start = start_ms

    while current_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": end_ms,
            "limit": MAX_LIMIT,
        }

        resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            break

        all_klines.extend(data)
        # Move start to after the last candle's open_time
        current_start = data[-1][0] + 60_000  # +1 minute in ms
        print(f"\rFetched {len(all_klines):,} candles...", end="", flush=True)

        if len(data) < MAX_LIMIT:
            break

        time.sleep(pause)

    print(f"\rFetched {len(all_klines):,} candles total.")

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "_ignore",
    ]
    df = pd.DataFrame(all_klines, columns=columns)
    df.drop(columns=["_ignore"], inplace=True)

    # Convert types
    for col in ["open", "high", "low", "close", "volume",
                "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[col] = df[col].astype(float)
    df["trades"] = df["trades"].astype(int)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    df.set_index("open_time", inplace=True)
    df.sort_index(inplace=True)

    # Remove duplicates if any
    df = df[~df.index.duplicated(keep="first")]

    return df


def save_data(df, path="btc_1m.csv"):
    """Save DataFrame to CSV."""
    df.to_csv(path)
    print(f"Saved {len(df):,} rows to {path}")


def load_data(path="btc_1m.csv"):
    """Load DataFrame from CSV."""
    df = pd.read_csv(path, index_col="open_time", parse_dates=True)
    print(f"Loaded {len(df):,} rows from {path}")
    return df
