import numpy as np
import pandas as pd

from forecasting.data import load_prices, load_sentiment
from forecasting.evaluate import chance_of_luck, score
from forecasting.features import HORIZON, build_features, build_targets
from forecasting.models import LOOKBACK, lstm_forecast, split


def test_features_ignore_the_future():
    prices = load_prices()
    changed = prices.copy()
    changed.iloc[3000:] *= 3
    pd.testing.assert_frame_equal(build_features(prices)[:3000], build_features(changed)[:3000])


def test_news_waits_one_day():
    days = load_prices().index
    _, news = load_sentiment(days)
    raw = pd.read_csv("data/sentiment_daily.csv", index_col="date", parse_dates=True)["News Sentiment"]
    assert news["fed_news"].loc["2015-06-10"] == raw.loc["2015-06-09"]


def test_targets_look_exactly_20_days_ahead():
    prices = load_prices()
    targets = build_targets(prices)
    close = prices["close"].to_numpy()
    assert np.isclose(targets["return"].iloc[500], close[500 + HORIZON] / close[500] - 1)
    daily = np.diff(np.log(close))[500:500 + HORIZON]
    assert np.isclose(np.exp(targets["volatility"].iloc[500]), np.sqrt((daily**2).mean() * 252))


def test_periods_do_not_overlap():
    days = load_prices().index
    train, validation, test = (np.flatnonzero(mask) for mask in split(days))
    assert train.max() + HORIZON < validation.min()
    assert validation.max() + HORIZON < test.min()


def test_lstm_never_sees_test_data():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(500, 3)), rng.normal(size=500)
    row = np.arange(500)
    train, validation = row < 250, (row >= 270) & (row < 350)
    first, _ = lstm_forecast(X, y, train, validation, seed=0, max_epochs=2)
    X2, y2 = X.copy(), y.copy()
    X2[400:], y2[370:] = 9, 9
    second, _ = lstm_forecast(X2, y2, train, validation, seed=0, max_epochs=2)
    np.testing.assert_allclose(first[LOOKBACK:400], second[LOOKBACK:400], atol=1e-6)


def test_lstm_can_learn_a_real_pattern():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(900, 2))
    y = X[:, 0] + 0.1 * rng.normal(size=900)
    row = np.arange(900)
    forecast, _ = lstm_forecast(X, y, row < 600, (row >= 600) & (row < 750), seed=0, max_epochs=12)
    assert np.corrcoef(forecast[750:], y[750:])[0, 1] > 0.8


def test_scores():
    actual = np.sin(np.arange(600) / 15) + np.random.default_rng(0).normal(size=600) / 5
    assert score(actual, actual, 0)["r2"] == 1
    assert chance_of_luck(actual, np.random.default_rng(1).normal(size=600)) > 0.01
