# The original 2025 version

The course project this repo grew out of, by Yulian Gogov and Sviatoslav Shevchenko (DS 340, Boston University,
December 2025). The full original, including the sentiment notebooks, is in
[Sviatoslav's repo](https://github.com/sshevche-cell/DS340Project).

**The paper's conclusions do not hold up.** Use the [new version](../README.md) instead.

| File | What it is |
|---|---|
| `paper.pdf` | The paper |
| `technical_notebook.ipynb` | Price data, features and the LSTM |

## What was wrong

1. **The test data was not unseen.** It decided when to stop training, and which of 12 setups to report.
2. **There was no simple comparison.** The model got the direction of the next 20 days right 49.9% of the time.
   Always guessing "up" would have been right about 66% of the time.
3. **The turning-point score was too easy.** The paper reports catching 61.8% of turns, 4.5 days early. A turn
   counted as caught if the forecast had the right sign on any of six days. A random signal that switches about
   every 20 days scores 61%, also 4.5 days early.
4. **It trained on fewer years than the paper says.** Days with missing sentiment were dropped, so training really
   covered 2011 to 2018, not 2000 to 2018.
5. **The trend labels were not used.** The paper describes bullish, bearish and choppy periods as training targets,
   but the model was trained on 20-day returns.
6. **Volume broke in January 2023.** From there on, "daily" volume was only the last hour of each day.

## What held up

The price pipeline and its checks, the daily sentiment table, the features and the LSTM design. The new version
builds on all of them.
