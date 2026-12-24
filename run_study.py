"""Run every forecast and save the results.

python run_study.py --simple     simple models only (seconds)
python run_study.py              simple models and the LSTM (slow)
Finished LSTM runs are saved in results/lstm_forecasts.csv, so a stopped study picks up where it left off.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from forecasting.data import load_prices, load_sentiment
from forecasting.evaluate import chance_of_luck, score
from forecasting.features import build_features, build_targets
from forecasting.models import TEST_START, linear_forecast, lstm_forecast, split

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = range(5)
torch.set_num_threads(4)  # more threads made training slower, not faster


def load_experiments():
    """Three sets of inputs. The two "from 2011" sets share the same days, so news is a fair comparison."""
    prices = load_prices()
    features, targets = build_features(prices), build_targets(prices)
    vix, news = load_sentiment(prices.index)
    market = features.join(np.log(vix).rename("log_vix"))
    with_news = market.join(news).dropna()
    with_news = with_news[:"2024-03-04"]  # the headline data ends here
    return {
        "market from 2000": market.dropna().join(targets).dropna(),
        "market from 2011": market.loc[with_news.index].join(targets).dropna(),
        "market + news from 2011": with_news.join(targets).dropna(),
    }


def simple_forecasts(table, target, train):
    """Forecasts that any useful LSTM should beat."""
    X, y = table.drop(columns=["return", "volatility"]), table[target].to_numpy()
    forecasts = {"Average": np.full(len(y), y[train].mean()), "Linear model": linear_forecast(X.to_numpy(), y, train)}
    if target == "volatility":
        forecasts["Last month's volatility"] = linear_forecast(np.log(X[["volatility_21d"]]).to_numpy(), y, train)
        forecasts["VIX"] = linear_forecast(X[["log_vix"]].to_numpy(), y, train)
    return forecasts


def main(simple_only):
    RESULTS.mkdir(exist_ok=True)
    saved = RESULTS / "lstm_forecasts.csv"
    lstm = pd.read_csv(saved, index_col=0, parse_dates=True) if saved.exists() else pd.DataFrame()
    rows = []

    for inputs, table in load_experiments().items():
        train, validation, test = split(table.index)
        X = table.drop(columns=["return", "volatility"]).to_numpy()
        for target in ("return", "volatility"):
            y = table[target].to_numpy()
            forecasts = simple_forecasts(table, target, train)

            for seed in SEEDS:
                name = f"{inputs} | {target} | {seed}"
                if name not in lstm and not simple_only:
                    start = time.time()
                    forecast, epochs = lstm_forecast(X, y, train, validation, seed)
                    column = pd.Series(forecast, index=table.index, name=name)[TEST_START:]
                    lstm = pd.concat([lstm, column], axis=1).sort_index()
                    lstm.to_csv(saved, float_format="%.6f")
                    print(f"{name}: {epochs} epochs, {time.time() - start:.0f}s", flush=True)
                if name in lstm:
                    full = lstm[name].reindex(table.index).to_numpy()
                    forecasts[f"LSTM, run {seed + 1}"] = full

            for model, forecast in forecasts.items():
                result = score(y[test], forecast[test], y[train].mean())
                if target == "volatility":
                    result["direction"] = np.nan  # volatility only goes one way: up from zero
                luck = np.nan if model == "Average" else chance_of_luck(y[test], forecast[test])
                rows.append({"inputs": inputs, "target": target, "model": model, **result, "chance_of_luck": luck,
                             "train_days": train.sum(), "test_days": test.sum()})

    scores = pd.DataFrame(rows)
    if simple_only:
        scores = scores[~scores["model"].str.startswith("LSTM")]
    scores.to_csv(RESULTS / "scores.csv", index=False, float_format="%.4f")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simple", action="store_true", help="skip the LSTM")
    print(main(parser.parse_args().simple).round(3).to_string(index=False))
