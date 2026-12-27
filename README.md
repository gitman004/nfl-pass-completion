# Pass completion probability from player positions

How likely is a pass to be completed, given where all 22 players are at the moment of the throw?

This project builds a completion probability model on NFL passes from the StatsBomb American Football open data, compares a deep learning model over player positions with a simple interpretable baseline, and evaluates both with game-level cross-validation.

![CI](https://github.com/gitman004/nfl-pass-completion/actions/workflows/ci.yml/badge.svg)

## Data

- **Source:** [StatsBomb American Football open data](https://github.com/statsbomb/amf-open-data) (#TB12DB release), seasons 2021 and 2022.
- **Events:** every pass with its passer, intended receiver, target location and outcome.
- **Low-frequency tracking:** the (x, y) position of every player at each event, so the full field configuration at the throw is known.
- **Sample:** 2,916 pass attempts from 37 games, 68.7 % completed. Throwaways, fake passes and passes without a known receiver or target are excluded.

Coordinates are oriented so the offense always attacks towards increasing x. The data itself is not redistributed: `scripts/download_data.sh` fetches it from the StatsBomb repository.

## Models

| Model | Input |
| --- | --- |
| Constant | Training-set completion rate |
| Logistic regression | 9 handcrafted features: air distance, downfield and lateral distance, receiver separation, nearest defender to the target, defenders within 5 yards of the target, pressure on the passer, receiver distance to the target, distance to the sideline |
| Player set transformer | The 22 players as a set: position relative to the target and to the passer, distances, team and role flags. A Transformer encoder lets players attend to each other; the receiver's embedding and a masked mean feed the output layer |
| Set transformer + features | The set transformer with the 9 baseline features added to its output layer |

The neural model is invariant to player order by construction, ignores padding slots, and is trained with field-mirroring augmentation (reflecting the play across the long axis), also used at test time. These properties are covered by unit tests.

## Evaluation

5-fold cross-validation **grouped by game**: no play from a test game is seen in training, which avoids leakage between plays of the same game. The neural models use an inner game-level validation split for early stopping. Uncertainty on AUC differences comes from a game-level bootstrap.

| Model | Log loss | Brier score | ROC AUC | Calibration error |
| --- | --- | --- | --- | --- |
| Constant | 0.622 | 0.215 | — | 0.000 |
| **Logistic regression** | **0.508** | **0.167** | **0.783** | 0.017 |
| Set transformer (positions only) | 0.542 | 0.182 | 0.740 | 0.010 |
| Set transformer + features | 0.512 | 0.169 | 0.778 | 0.014 |
| *StatsBomb completion probability (reference)* | *0.522* | *0.173* | *0.764* | *0.027* |

AUC difference with the baseline (game-level bootstrap, 95 % interval): set transformer −0.043 [−0.057, −0.029], set transformer + features −0.005 [−0.008, −0.002].

![Calibration](results/figures/calibration.png)

## Findings

- **The simple baseline wins at this data size.** With fewer than 3,000 passes, the logistic regression on 9 well-chosen features beats the set transformer trained on raw positions, and adding those features to the network brings it level but not above. The network has to rediscover geometry that the features give for free; it needs more data to pay off.
- **All models are well calibrated** (calibration error below 0.03), so the probabilities can be read at face value.
- **What drives completion:** air distance and the receiver's distance to the target lower the probability; space around the target (nearest defender, receiver separation) and time for the passer raise it.

![Baseline coefficients](results/figures/logistic_coefficients.png)

- **Reviewing the errors shows what is missing.** The least expected completions are deep throws where the receiver is still far from the landing spot when the ball leaves the passer's hand: he runs under the ball. Positions alone do not capture this, because the data has no player velocities.

![Plays to review](results/figures/review_plays.png)

The StatsBomb reference is given for context only: it is not built from the same inputs, and the target location used here describes where the ball was thrown, which a model computed strictly before the throw would not know.

## Next steps

- Use the high-frequency tracking (10 Hz) to add player speed and direction: this is exactly what the error review points to.
- Train on more seasons, then revisit the set transformer and graph models against the baseline.
- Model the probability frame by frame during the play rather than at the throw only.

## Run it

```bash
pip install -r requirements.txt
./scripts/download_data.sh
PYTHONPATH=src python -m passprob.evaluate   # writes results/ (about 3 minutes on a laptop CPU)
pytest -q                                    # unit tests, no data needed
```

## Project structure

```
src/passprob/
├── data.py       pass selection, joining events with tracking, features
├── model.py      player set transformer, mirroring augmentation, training loop
├── evaluate.py   grouped cross-validation, metrics, bootstrap, report
└── plots.py      calibration, coefficients and play review figures
tests/            data processing and model invariances
results/          metrics.json, out-of-fold predictions, figures
```

Data provided by StatsBomb under the [StatsBomb Public Data User Agreement](https://github.com/statsbomb/amf-open-data/blob/main/LICENSE.pdf).
