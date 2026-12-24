"""Turn prices into model inputs, and define what the models predict."""
import numpy as np
import pandas as pd

HORIZON = 20  # trading days ahead
WINDOWS = [1, 5, 21, 63, 126, 252]  # about 1 day, 1 week, 1 month, 3 months, 6 months, 1 year


def build_features(prices):
    """Past returns, volume changes and volatility. Each row uses only that day and earlier."""
    log_price = np.log(prices["close"])
    log_volume = np.log(prices["volume"])
    daily = log_price.diff()

    columns = {}
    for w in WINDOWS:
        columns[f"return_{w}d"] = log_price.diff(w)
        columns[f"volume_change_{w}d"] = log_volume.diff(w)
        if w > 1:
            columns[f"volatility_{w}d"] = annual_volatility(daily, w)
    return pd.DataFrame(columns)


def annual_volatility(daily, window):
    return np.sqrt((daily**2).rolling(window).mean() * 252)


def build_targets(prices):
    """What happens over the next 20 trading days."""
    log_price = np.log(prices["close"])
    future_volatility = annual_volatility(log_price.diff(), HORIZON).shift(-HORIZON)
    return pd.DataFrame({
        "return": prices["close"].shift(-HORIZON) / prices["close"] - 1,
        "volatility": np.log(future_volatility),  # the log keeps a few crashes from dominating
    })
