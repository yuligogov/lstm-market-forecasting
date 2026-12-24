"""Score forecasts on the test period."""
import numpy as np


def score(actual, forecast, train_mean):
    """Compare forecasts with what happened.

    r2: share of the variation explained, compared with always guessing the training average.
        Above 0 is better than that guess, below 0 is worse.
    correlation: do higher forecasts go with higher outcomes?
    direction: how often the forecast and outcome have the same sign (only useful for returns).
    """
    error = ((actual - forecast) ** 2).sum()
    constant = np.ptp(forecast) < 1e-12
    return {
        "r2": 1 - error / ((actual - train_mean) ** 2).sum(),
        "correlation": np.nan if constant else np.corrcoef(actual, forecast)[0, 1],
        "direction": (np.sign(actual) == np.sign(forecast)).mean(),
    }


def chance_of_luck(actual, forecast, gap=60):
    """Share of time-shifted copies of the forecast that match the outcome at least as well.

    Neighboring days share most of their next 20 days, so ordinary p-values look far too good.
    Shifting the whole forecast in time keeps its shape but breaks any real link.
    """
    real = np.corrcoef(actual, forecast)[0, 1]
    shifts = range(gap, len(actual) - gap)
    return np.mean([np.corrcoef(actual, np.roll(forecast, s))[0, 1] >= real for s in shifts])
