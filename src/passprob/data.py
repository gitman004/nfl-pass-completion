"""Builds a pass-level dataset from StatsBomb event data and low-frequency tracking.

Coordinates in the StatsBomb data are already oriented so that the offense
attacks towards increasing x, with y across the width of the field (0 to 53.3 yards).
Each pass is described by the positions of all players at the moment of the throw.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MAX_PLAYERS = 23
POSITION_SCALE = 10.0  # yards; keeps neural inputs around unit scale
FIELD_WIDTH = 53.33
SEASONS = ("2021_2022", "2022_2023")

# Per-player feature layout used by the neural model.
PLAYER_FEATURES = (
    "dx_target", "dy_target",   # position relative to the pass target
    "dx_passer", "dy_passer",   # position relative to the passer
    "is_offense", "is_receiver", "is_passer",
    "dist_target", "dist_receiver",  # distances to the target and to the receiver
)


def parse_event_types(raw: str) -> list[str]:
    """Turns a Postgres-style array such as '{"Defender Touched",Pass}' into a list."""
    return [token.strip().strip('"') for token in raw.strip("{}").split(",") if token.strip()]


def select_passes(events: pd.DataFrame) -> pd.DataFrame:
    """Keeps forward-pass attempts with a known outcome, receiver and target location."""
    types = events["event_types"].fillna("").map(parse_event_types)
    is_pass = types.map(lambda tokens: "Pass" in tokens)
    passes = events[is_pass].copy()
    passes = passes[passes["event_success"].notna()]
    passes = passes[passes["event_pass_throwaway"] != True]  # noqa: E712 - pandas comparison
    passes = passes.dropna(subset=["receiver_player_id", "event_pass_target_x", "event_pass_target_y"])
    passes["completed"] = passes["event_success"].astype(bool).astype(int)
    return passes


@dataclass
class PassDataset:
    players: np.ndarray       # (n, MAX_PLAYERS, len(PLAYER_FEATURES))
    mask: np.ndarray          # (n, MAX_PLAYERS) True where a player is present
    handcrafted: pd.DataFrame # (n, k) features for the baseline model
    labels: np.ndarray        # (n,) 1 = completed
    groups: np.ndarray        # (n,) game id, used for grouped cross-validation
    meta: pd.DataFrame        # identifiers, coordinates and StatsBomb reference probability

    def __len__(self) -> int:
        return len(self.labels)


def handcrafted_features(passer: np.ndarray, target: np.ndarray, receiver: np.ndarray, defenders: np.ndarray) -> dict[str, float]:
    """Interpretable features describing the throw, the receiver's space and the pressure."""
    def nearest(point: np.ndarray) -> float:
        return float(np.min(np.linalg.norm(defenders - point, axis=1))) if len(defenders) else 30.0

    to_target = np.linalg.norm(defenders - target, axis=1) if len(defenders) else np.array([30.0])
    return {
        "air_distance": float(np.linalg.norm(target - passer)),
        "downfield": float(target[0] - passer[0]),
        "lateral": float(abs(target[1] - passer[1])),
        "receiver_to_target": float(np.linalg.norm(target - receiver)),
        "receiver_separation": nearest(receiver),
        "defender_to_target": nearest(target),
        "defenders_within_5yd_of_target": float(np.sum(to_target < 5.0)),
        "pressure_distance": nearest(passer),
        "target_to_sideline": float(min(target[1], FIELD_WIDTH - target[1])),
    }


def build_pass_dataset(events: pd.DataFrame, tracking: pd.DataFrame) -> PassDataset:
    passes = select_passes(events)
    frames = tracking[tracking["event_uuid"].isin(passes["event_uuid"])]
    frames_by_event = {uuid: frame for uuid, frame in frames.groupby("event_uuid")}

    players, masks, rows, labels, groups, meta = [], [], [], [], [], []
    for p in passes.itertuples(index=False):
        frame = frames_by_event.get(p.event_uuid)
        if frame is None:
            continue
        xy = frame[["track_x", "track_y"]].to_numpy(dtype=float)
        is_offense = (frame["team_id"].to_numpy() == p.team_id)
        is_passer = (frame["player_id"].to_numpy() == p.player_id)
        is_receiver = (frame["player_id"].to_numpy() == p.receiver_player_id)
        if not is_passer.any() or not is_receiver.any():
            continue

        passer = xy[is_passer][0]
        receiver = xy[is_receiver][0]
        target = np.array([p.event_pass_target_x, p.event_pass_target_y], dtype=float)
        defenders = xy[~is_offense]

        features = np.column_stack([
            (xy - target) / POSITION_SCALE,
            (xy - passer) / POSITION_SCALE,
            is_offense.astype(float),
            is_receiver.astype(float),
            is_passer.astype(float),
            np.linalg.norm(xy - target, axis=1) / POSITION_SCALE,
            np.linalg.norm(xy - receiver, axis=1) / POSITION_SCALE,
        ])[:MAX_PLAYERS]
        padded = np.zeros((MAX_PLAYERS, len(PLAYER_FEATURES)))
        padded[: len(features)] = features
        mask = np.zeros(MAX_PLAYERS, dtype=bool)
        mask[: len(features)] = True

        players.append(padded)
        masks.append(mask)
        rows.append(handcrafted_features(passer, target, receiver, defenders))
        labels.append(p.completed)
        groups.append(p.game_id)
        meta.append({
            "event_uuid": p.event_uuid,
            "game_id": p.game_id,
            "team": p.team_name,
            "passer": p.player_name,
            "receiver": p.receiver_player_name,
            "target_x": target[0],
            "target_y": target[1],
            "statsbomb_comp_prob": p.event_pass_comp_prob,
        })

    return PassDataset(
        players=np.asarray(players, dtype=np.float32),
        mask=np.asarray(masks),
        handcrafted=pd.DataFrame(rows),
        labels=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(groups),
        meta=pd.DataFrame(meta),
    )


def load_raw(data_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    events = pd.concat(
        [pd.read_csv(data_dir / f"events_{s}.csv", low_memory=False) for s in SEASONS], ignore_index=True
    )
    tracking = pd.concat([pd.read_parquet(data_dir / f"lft_{s}.parquet") for s in SEASONS], ignore_index=True)
    return events, tracking


def frame_for_event(tracking: pd.DataFrame, event_uuid: str) -> pd.DataFrame:
    return tracking[tracking["event_uuid"] == event_uuid]
