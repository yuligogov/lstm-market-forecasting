"""The charts used in the notebook and README."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

BLUE, GRAY, ORANGE = "#257de0", "#a9a9a6", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e2"


def _axes(title, size=(9, 4.2)):
    fig, ax = plt.subplots(figsize=size, dpi=130, facecolor="white")
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def average_lstm(scores):
    """Replace the five LSTM runs with their average, keeping the lowest and highest R2."""
    lstm = scores["model"].str.startswith("LSTM")
    groups = scores[lstm].groupby(["inputs", "target"], sort=False)
    mean = groups[["r2", "correlation", "direction"]].mean()
    mean["low"], mean["high"] = groups["r2"].min(), groups["r2"].max()
    mean = mean.reset_index().assign(model="LSTM (average of 5 runs)")
    return pd.concat([scores[~lstm], mean], ignore_index=True)


def compare_models(scores, inputs, target, title):
    """R2 of every model, with a line showing the spread of the LSTM runs."""
    table = average_lstm(scores).query("inputs == @inputs and target == @target and model != 'Average'")
    table = table.sort_values("r2")
    fig, ax = _axes(title, size=(9, 0.7 * len(table) + 1.4))
    colors = [BLUE if name.startswith("LSTM") else GRAY for name in table["model"]]
    ax.barh(table["model"], table["r2"], color=colors, height=0.55)
    for y, row in enumerate(table.itertuples()):
        edge = row.r2
        if row.model.startswith("LSTM"):
            ax.plot([row.low, row.high], [y, y], color=INK, lw=1.5)
            edge = min(row.low, edge) if row.r2 < 0 else max(row.high, edge)
        left = row.r2 < 0
        ax.annotate(f"{row.r2:.2f}", (edge, y), xytext=(-6 if left else 6, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", color=MUTED, fontsize=10)
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("R² on 2019 to 2024 (0 = no better than guessing the average)", color=MUTED)
    ax.margins(x=0.14)
    fig.tight_layout()
    return fig


def volatility_over_time(actual, lstm, vix):
    """What happened, next to two forecasts of it. All three are log volatility."""
    fig, ax = _axes("Volatility over the next 20 trading days: forecast and actual")
    for name, line, color, width in (("Actual", actual, GRAY, 2.2), ("VIX forecast", vix, ORANGE, 1.4),
                                     ("LSTM forecast", lstm, BLUE, 1.4)):
        ax.plot(line.index, np.exp(line), color=color, lw=width, label=name)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper right")
    fig.tight_layout()
    return fig
