"""Split the data by time, then train the simple models and the LSTM."""
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from torch import nn

from forecasting.features import HORIZON

VALIDATION_START = "2016-01-01"
TEST_START = "2019-01-01"
LOOKBACK = 120  # days of history the LSTM sees


def split(dates):
    """Train, validation and test masks.

    The last 20 days of train and validation are dropped, because their targets
    reach into the next period.
    """
    validation = dates.searchsorted(np.datetime64(VALIDATION_START))
    test = dates.searchsorted(np.datetime64(TEST_START))
    row = np.arange(len(dates))
    return row < validation - HORIZON, (row >= validation) & (row < test - HORIZON), row >= test


def linear_forecast(X, y, train):
    """Ridge regression: a straight-line model that avoids extreme weights."""
    scaler = StandardScaler().fit(X[train])
    model = RidgeCV(np.logspace(-2, 5, 15)).fit(scaler.transform(X[train]), y[train])
    return model.predict(scaler.transform(X))


class LSTM(nn.Module):
    """Same shape as the 2025 model: two LSTM layers, then two dense layers."""

    def __init__(self, inputs):
        super().__init__()
        self.first = nn.LSTM(inputs, 64, batch_first=True)
        self.second = nn.LSTM(64, 32, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        x, _ = self.first(x)
        x, _ = self.second(self.drop(x))
        return self.out(self.drop(x[:, -1])).squeeze(-1)


def lstm_forecast(X, y, train, validation, seed, max_epochs=60, patience=8):
    """Train on the train period, stop when validation stops improving, forecast every day.

    The test period is never used here. Returns forecasts (the first LOOKBACK - 1 days
    are missing) and the number of epochs run.
    """
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X[train])
    center, spread = y[train].mean(), y[train].std()
    inputs = torch.tensor(scaler.transform(X), dtype=torch.float32)
    target = torch.tensor((y - center) / spread, dtype=torch.float32)

    windows = inputs.unfold(0, LOOKBACK, 1).transpose(1, 2)  # windows[i] ends on day i + LOOKBACK - 1
    first = LOOKBACK - 1
    train_days = torch.tensor(np.flatnonzero(train[first:]))
    validation_days = torch.tensor(np.flatnonzero(validation[first:]))
    target = target[first:]

    model = LSTM(X.shape[1])
    optimizer = torch.optim.Adam(model.parameters())
    best_loss, best_weights, waited = np.inf, None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_days[torch.randperm(len(train_days))].split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(windows[batch]), target[batch])
            loss.backward()
            optimizer.step()

        loss = nn.functional.mse_loss(_predict(model, windows[validation_days]), target[validation_days]).item()
        if loss < best_loss:
            best_loss, waited = loss, 0
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break

    model.load_state_dict(best_weights)
    forecast = np.full(len(X), np.nan)
    forecast[first:] = _predict(model, windows).numpy() * spread + center
    return forecast, epoch


@torch.no_grad()
def _predict(model, windows):
    model.eval()
    return torch.cat([model(part) for part in windows.split(512)])
