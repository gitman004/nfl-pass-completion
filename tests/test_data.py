import numpy as np
import pandas as pd
import pytest

from passprob.data import PLAYER_FEATURES, POSITION_SCALE, build_pass_dataset, parse_event_types, select_passes


def make_event(**overrides):
    event = {
        "event_uuid": "e1", "game_id": 1, "team_id": 10, "team_name": "Home",
        "event_types": "{Pass}", "event_success": True, "event_pass_throwaway": False,
        "player_id": 100, "player_name": "QB", "receiver_player_id": 101, "receiver_player_name": "WR",
        "event_pass_target_x": 30.0, "event_pass_target_y": 20.0, "event_pass_comp_prob": 0.7,
    }
    event.update(overrides)
    return event


def make_frame(event_uuid="e1"):
    rows = [
        (10, 100, 20.0, 25.0),  # passer
        (10, 101, 29.0, 20.0),  # receiver, 1 yard from the target
        (20, 200, 32.0, 20.0),  # defender 3 yards from the receiver
        (20, 201, 21.0, 25.0),  # rusher 1 yard from the passer
    ]
    return pd.DataFrame(
        [{"event_uuid": event_uuid, "team_id": t, "player_id": p, "player_name": str(p), "track_x": x, "track_y": y}
         for t, p, x, y in rows]
    )


def test_parse_event_types_handles_quotes_and_multiple_tokens():
    assert parse_event_types('{"Defender Touched",Intercepted,Pass}') == ["Defender Touched", "Intercepted", "Pass"]
    assert parse_event_types("{}") == []


def test_select_passes_keeps_only_real_pass_attempts():
    events = pd.DataFrame([
        make_event(event_uuid="ok"),
        make_event(event_uuid="fake", event_types='{"Fake Pass",Fake}'),
        make_event(event_uuid="hit", event_types="{Passer-Hit}"),
        make_event(event_uuid="throwaway", event_pass_throwaway=True),
        make_event(event_uuid="unknown", event_success=None),
        make_event(event_uuid="no_target", event_pass_target_x=None),
    ])
    assert select_passes(events)["event_uuid"].tolist() == ["ok"]


def test_build_pass_dataset_computes_geometry():
    ds = build_pass_dataset(pd.DataFrame([make_event()]), make_frame())

    assert len(ds) == 1
    assert ds.labels.tolist() == [1]
    row = ds.handcrafted.iloc[0]
    assert row["receiver_separation"] == pytest.approx(3.0)
    assert row["pressure_distance"] == pytest.approx(1.0)
    assert row["receiver_to_target"] == pytest.approx(1.0)
    assert row["downfield"] == pytest.approx(10.0)
    assert row["defenders_within_5yd_of_target"] == 1.0

    assert ds.players.shape == (1, 23, len(PLAYER_FEATURES))
    assert ds.mask[0].sum() == 4
    receiver = ds.players[0][ds.players[0][:, PLAYER_FEATURES.index("is_receiver")] == 1][0]
    assert receiver[PLAYER_FEATURES.index("dx_target")] == pytest.approx(-1.0 / POSITION_SCALE)


def test_passes_without_tracking_or_receiver_are_skipped():
    events = pd.DataFrame([make_event(event_uuid="missing"), make_event(receiver_player_id=999)])
    ds = build_pass_dataset(events, make_frame())
    assert len(ds) == 0
