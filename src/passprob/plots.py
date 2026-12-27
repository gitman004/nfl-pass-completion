"""Figures: calibration, baseline coefficients and play-level review."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import FIELD_WIDTH, frame_for_event

LABELS = {
    "logistic": "Logistic regression (9 features)",
    "set_transformer": "Set transformer (positions only)",
    "hybrid": "Set transformer + features",
}
SOURCE = "Data: StatsBomb American Football open data"


def plot_calibration(oof: pd.DataFrame, path: Path, bins: int = 10) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Perfect calibration")
    edges = np.linspace(0, 1, bins + 1)
    for name, label in LABELS.items():
        idx = np.clip(np.digitize(oof[name], edges) - 1, 0, bins - 1)
        grouped = oof.assign(bin=idx).groupby("bin")
        ax.plot(grouped[name].mean(), grouped["y"].mean(), marker="o", label=label)
    ax.set(xlabel="Predicted completion probability", ylabel="Observed completion rate", xlim=(0, 1), ylim=(0, 1))
    ax.set_title("Out-of-fold calibration (grouped by game)")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.01, SOURCE, fontsize=7, color="grey")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(coefficients: dict[str, float], path: Path) -> None:
    s = pd.Series(coefficients).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(s.index, s.values, color=["#c0392b" if v < 0 else "#2471a3" for v in s.values])
    ax.axvline(0, c="black", lw=0.8)
    ax.set_xlabel("Standardised coefficient (log-odds of completion)")
    ax.set_title("Baseline: what drives completion?")
    fig.text(0.01, 0.01, SOURCE, fontsize=7, color="grey")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_play(ax, frame: pd.DataFrame, row: pd.Series, model: str) -> None:
    offense_team = frame.loc[frame["player_name"] == row["passer"], "team_id"]
    is_offense = frame["team_id"] == (offense_team.iloc[0] if len(offense_team) else None)
    ax.set_facecolor("#e8f1e4")
    ax.scatter(frame.loc[is_offense, "track_x"], frame.loc[is_offense, "track_y"], c="#2471a3", s=30, label="Offense")
    ax.scatter(frame.loc[~is_offense, "track_x"], frame.loc[~is_offense, "track_y"], c="#c0392b", s=30, marker="x", label="Defense")
    receiver = frame[frame["player_name"] == row["receiver"]]
    ax.scatter(receiver["track_x"], receiver["track_y"], s=120, facecolors="none", edgecolors="black", label="Receiver")
    passer = frame[frame["player_name"] == row["passer"]]
    if len(passer):
        ax.annotate("", xy=(row["target_x"], row["target_y"]), xytext=(passer["track_x"].iloc[0], passer["track_y"].iloc[0]),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1))
    ax.scatter([row["target_x"]], [row["target_y"]], marker="*", s=160, c="gold", edgecolors="black", label="Target")
    x_min = min(frame["track_x"].min(), row["target_x"]) - 3
    x_max = max(frame["track_x"].max(), row["target_x"]) + 3
    ax.set(xlim=(x_min, x_max), ylim=(0, FIELD_WIDTH), xticks=[], yticks=[])
    ax.set_aspect("equal")
    outcome = "complete" if row["y"] == 1 else "incomplete"
    ax.set_title(f"P(complete) = {row[model]:.0%}, pass was {outcome}", fontsize=9)


def plot_review_plays(oof: pd.DataFrame, tracking: pd.DataFrame, path: Path, model: str = "logistic") -> None:
    """Most confident errors: the plays worth reviewing on video with analysts."""
    misses = oof[oof["y"] == 0].nlargest(2, model)
    surprises = oof[oof["y"] == 1].nsmallest(2, model)
    rows = pd.concat([misses, surprises])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (_, row) in zip(axes.ravel(), rows.iterrows()):
        draw_play(ax, frame_for_event(tracking, row["event_uuid"]), row, model)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Plays to review — {LABELS[model]}\nconfident misses (top), unlikely completions (bottom)", fontsize=11)
    fig.text(0.01, 0.01, SOURCE + " — offense attacks to the right", fontsize=7, color="grey")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
