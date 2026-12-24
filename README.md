# Can an LSTM Beat Simple Forecasts of the Stock Market?

An LSTM is a neural network that reads sequences, so it seems like a natural fit for market data. This project gives
one 25 years of Nasdaq-100 prices (QQQ), the VIX and news sentiment, and asks it to predict the next 20 trading days.

**Short answer:** it cannot predict returns. It can predict volatility, but no better than the VIX, a single
number anyone can look up.

![How well each model predicts volatility](images/volatility_models.png)

*The black line shows the range of five LSTM training runs.*

## Where to start

1. **Read this page** for the idea and the results (3 minutes).
2. **Open [lstm_market_forecasting.ipynb](lstm_market_forecasting.ipynb)** for the full walkthrough. It is already
   run, so you can read it on GitHub without installing anything.
3. **Look in [forecasting/](forecasting)** for the code, in this order: `data.py`, `features.py`, `models.py`,
   `evaluate.py`.
4. **See [original_2025/](original_2025)** for the course project this grew out of, and what it got wrong.

Using an AI assistant? Give it this repo and ask it to start with this README, then the notebook, then `forecasting/`.
The results in `original_2025/` are kept for history and should not be used.

## How it works

1. **Data:** daily QQQ prices from 1999 to 2024, the VIX, and a daily sentiment table (Federal Reserve news
   sentiment, the CNN Fear & Greed index, and FinBERT scores of news headlines).
2. **Inputs:** past returns, volume changes and volatility over windows from 1 day to 1 year.
3. **Targets:** the return, and the volatility, of the next 20 trading days.
4. **Models:** a two-layer LSTM that sees 120 days at a time, against simple forecasts: the historical average,
   last month's volatility, the VIX, and a linear model.
5. **Test:** train on data before 2016, use 2016 to 2018 to decide when to stop training, and score once on
   2019 to 2024. The LSTM is trained five times from different random starts, because one run can be lucky.

R² is the main score. 0 means no better than always guessing the historical average, and 1 is perfect.

## Results

**Returns: no skill.** Trained on the full history, the LSTM was worse than guessing the average in all five runs.

| Forecast of the next 20 days' return | R² | Right direction |
|---|---|---|
| Historical average (always "up") | 0.00 | 68% |
| Linear model | -0.10 | 54% |
| LSTM, average of 5 runs | -0.21 | 61% |

**Volatility: real skill, but the VIX is just as good.**

| Forecast of the next 20 days' volatility | R² |
|---|---|
| VIX alone | 0.38 |
| Linear model | 0.37 |
| LSTM, average of 5 runs | 0.36 (runs from 0.30 to 0.39) |
| Last month's volatility | 0.29 |

**News sentiment helped the LSTM, but not enough.** Sentiment data starts in 2011, so this comparison uses fewer
years. Every LSTM run with news beat every run without it, but the VIX alone still did better, and news made the
linear model worse.

| Volatility forecast, trained from 2011 | Without news | With news |
|---|---|---|
| LSTM, average of 5 runs | 0.15 | 0.42 |
| Linear model | 0.36 | 0.25 |
| VIX alone | 0.50 | not used |

![Volatility forecasts and what happened](images/volatility_over_time.png)

## What is in the repo

| File | What it is |
|---|---|
| [lstm_market_forecasting.ipynb](lstm_market_forecasting.ipynb) | The full walkthrough, already run |
| [forecasting/](forecasting) | The code: data, features, models, scoring and charts |
| [data/](data) | Daily QQQ prices and the daily sentiment table |
| [run_study.py](run_study.py) | Trains every model and saves the scores in [results/](results) |
| [tests/](tests) | Checks, including that inputs ignore the future and the LSTM never sees test data |
| [original_2025/](original_2025) | The first version: paper, notebook and notes on its problems |

## Run it yourself (optional)

Needs Python 3.11 or newer. The data and the LSTM forecasts are included.

```
pip install -r requirements.txt
jupyter notebook lstm_market_forecasting.ipynb    # walkthrough, about a minute
python run_study.py                               # rebuild the scores from saved forecasts
python -m pytest                                  # tests
```

To train the LSTM again, delete `results/lstm_forecasts.csv` first. All 30 runs take roughly 15 minutes on a laptop.
Exact numbers can differ slightly between computers.

## Limits

- One fund and one test period, which includes the 2020 crash. Another period could rank the models differently.
- Each day shares most of its next 20 days with its neighbors, so there is far less independent data than the number
  of days suggests.
- Only one LSTM design was tested. A different one might do better.
- The headline data ends in March 2024, so the news comparison does too.

## Credits

Built by Yulian Gogov: data engineering, features, models and evaluation. **Sviatoslav Shevchenko** built the
sentiment data. It started as our DS 340 project at Boston University, and the
[original repo](https://github.com/sshevche-cell/DS340Project) has the full sentiment work.

The 2026 rebuild was done with help from AI coding tools. For learning, not investment advice.
