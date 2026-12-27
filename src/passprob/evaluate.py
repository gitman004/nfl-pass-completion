"""Grouped cross-validation of the baseline and neural models.

Folds are split by game so that no play from a test game is seen during training.
Usage: python -m passprob.evaluate --data-dir data/raw --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import PassDataset, build_pass_dataset, load_raw
from .model import predict, train_model

MODELS = ("constant", "logistic", "set_transformer", "hybrid")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    error = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            error += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(error)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def bootstrap_auc_gain(y, p_a, p_b, groups, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Game-level bootstrap of AUC(p_a) - AUC(p_b), keeping plays of a game together."""
    rng = np.random.default_rng(seed)
    games = np.unique(groups)
    by_game = {g: np.flatnonzero(groups == g) for g in games}
    gains = []
    for _ in range(n_boot):
        idx = np.concatenate([by_game[g] for g in rng.choice(games, size=len(games))])
        if len(np.unique(y[idx])) < 2:
            continue
        gains.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    gains = np.asarray(gains)
    return {"mean": float(gains.mean()), "ci_low": float(np.quantile(gains, 0.025)), "ci_high": float(np.quantile(gains, 0.975))}


def cross_validate(ds: PassDataset, n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    oof = pd.DataFrame({"y": ds.labels, "game_id": ds.groups, "fold": -1})
    for name in MODELS:
        oof[name] = np.nan

    X = ds.handcrafted.to_numpy()
    for fold, (train, test) in enumerate(GroupKFold(n_splits=n_splits).split(X, ds.labels, ds.groups)):
        oof.loc[test, "fold"] = fold
        oof.loc[test, "constant"] = ds.labels[train].mean()

        scaler = StandardScaler().fit(X[train])
        Xs = scaler.transform(X)
        baseline = LogisticRegression(max_iter=1000).fit(Xs[train], ds.labels[train])
        oof.loc[test, "logistic"] = baseline.predict_proba(Xs[test])[:, 1]

        # Inner validation split by game for early stopping.
        rng = np.random.default_rng(seed + fold)
        train_games = np.unique(ds.groups[train])
        val_games = rng.choice(train_games, size=max(1, len(train_games) // 6), replace=False)
        is_val = np.isin(ds.groups[train], val_games)
        fit, val = train[~is_val], train[is_val]
        val_set = (ds.players[val], ds.mask[val], ds.labels[val])

        positions_only = train_model(ds.players[fit], ds.mask[fit], ds.labels[fit], val=val_set, seed=seed + fold)
        oof.loc[test, "set_transformer"] = predict(positions_only, ds.players[test], ds.mask[test])

        hybrid = train_model(
            ds.players[fit], ds.mask[fit], ds.labels[fit], val=val_set,
            global_features=Xs[fit], val_global=Xs[val], seed=seed + fold,
        )
        oof.loc[test, "hybrid"] = predict(hybrid, ds.players[test], ds.mask[test], Xs[test])
    return oof


def logistic_coefficients(ds: PassDataset) -> pd.Series:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(ds.handcrafted, ds.labels)
    return pd.Series(pipe[-1].coef_[0], index=ds.handcrafted.columns).sort_values()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    events, tracking = load_raw(args.data_dir)
    ds = build_pass_dataset(events, tracking)
    print(f"{len(ds)} passes from {len(np.unique(ds.groups))} games, completion rate {ds.labels.mean():.1%}")

    oof = cross_validate(ds)
    oof = pd.concat([oof, ds.meta.drop(columns=["game_id"])], axis=1)
    oof.to_csv(out / "oof_predictions.csv", index=False)

    y = oof["y"].to_numpy()
    report = {
        "n_passes": int(len(ds)),
        "n_games": int(len(np.unique(ds.groups))),
        "completion_rate": float(y.mean()),
        "models": {name: metrics(y, oof[name].to_numpy()) for name in MODELS},
        "per_fold_auc": {
            name: [round(float(roc_auc_score(g["y"], g[name])), 4) for _, g in oof.groupby("fold")]
            for name in MODELS[1:]
        },
        "auc_gain_vs_logistic": {
            name: bootstrap_auc_gain(y, oof[name].to_numpy(), oof["logistic"].to_numpy(), ds.groups)
            for name in ("set_transformer", "hybrid")
        },
    }
    ref = oof["statsbomb_comp_prob"].notna()
    report["statsbomb_reference_subset"] = {
        "n_passes": int(ref.sum()),
        **{name: metrics(y[ref], oof.loc[ref, name].to_numpy()) for name in ("logistic", "set_transformer", "hybrid", "statsbomb_comp_prob")},
    }
    report["logistic_coefficients"] = logistic_coefficients(ds).round(3).to_dict()
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["models"], indent=2))

    from .plots import plot_calibration, plot_coefficients, plot_review_plays
    plot_calibration(oof, out / "figures" / "calibration.png")
    plot_coefficients(report["logistic_coefficients"], out / "figures" / "logistic_coefficients.png")
    best = min(MODELS[1:], key=lambda name: report["models"][name]["log_loss"])
    plot_review_plays(oof, tracking, out / "figures" / "review_plays.png", model=best)


if __name__ == "__main__":
    main()
