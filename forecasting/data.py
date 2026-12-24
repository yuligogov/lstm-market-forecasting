"""Load daily QQQ prices and the daily sentiment table."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def download_prices(end="2025-01-01"):
    """Save daily QQQ prices from Yahoo Finance, adjusted for dividends and splits."""
    import yfinance as yf

    bars = yf.download("QQQ", start="1999-03-10", end=end, auto_adjust=True, multi_level_index=False, progress=False)
    bars = bars.rename(columns=str.lower)[["close", "volume"]]
    bars.index.name = "date"
    bars.to_csv(DATA / "qqq_daily.csv", float_format="%.4f")


def load_prices():
    return pd.read_csv(DATA / "qqq_daily.csv", index_col="date", parse_dates=True)


def load_sentiment(trading_days):
    """VIX and news sentiment for each trading day, using only what was already published."""
    raw = pd.read_csv(DATA / "sentiment_daily.csv", index_col="date", parse_dates=True)
    raw["Fear Greed"] = raw["Fear Greed"].replace(0, np.nan)  # zeros are placeholders for missing days

    vix = raw["VIXCLS"].reindex(trading_days).ffill()
    columns = {
        "Fear Greed": "fear_greed",
        "News Sentiment": "fed_news",
        "finbert_v1_smooth7": "headlines_7d",
        "finbert_v1_smooth30": "headlines_30d",
    }
    # Fill short gaps, then wait one trading day: some of the day's news comes out after the close.
    news = raw[list(columns)].rename(columns=columns).ffill(limit=7).reindex(trading_days).shift(1)
    return vix.rename("vix"), news


if __name__ == "__main__":
    download_prices()
