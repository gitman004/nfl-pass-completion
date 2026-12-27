import numpy as np
import torch

from passprob.evaluate import expected_calibration_error
from passprob.model import PlayerSetTransformer, mirror_y, predict, train_model

N_FEATURES = 9


def random_plays(n=8, players=23, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, players, N_FEATURES, generator=g)
    x[..., 4:7] = 0.0
    x[:, 0, 5] = 1.0  # receiver flag
    mask = torch.ones(n, players, dtype=torch.bool)
    return x, mask


def test_prediction_does_not_depend_on_player_order():
    torch.manual_seed(0)
    model = PlayerSetTransformer(N_FEATURES).eval()
    x, mask = random_plays()
    perm = torch.randperm(x.shape[1])
    with torch.no_grad():
        assert torch.allclose(model(x, mask), model(x[:, perm], mask[:, perm]), atol=1e-5)


def test_padding_players_are_ignored():
    torch.manual_seed(0)
    model = PlayerSetTransformer(N_FEATURES).eval()
    x, mask = random_plays()
    padded_x = torch.cat([x, torch.randn(x.shape[0], 3, N_FEATURES)], dim=1)
    padded_x[:, -3:, 5] = 0.0
    padded_mask = torch.cat([mask, torch.zeros(x.shape[0], 3, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(x, mask), model(padded_x, padded_mask), atol=1e-5)


def test_mirror_is_an_involution_on_lateral_coordinates_only():
    x, _ = random_plays()
    assert torch.equal(mirror_y(mirror_y(x)), x)
    flipped = mirror_y(x)
    assert torch.equal(flipped[..., 0], x[..., 0])
    assert torch.equal(flipped[..., 1], -x[..., 1])


def test_training_learns_a_simple_signal():
    rng = np.random.default_rng(0)
    n = 400
    players = rng.normal(size=(n, 6, N_FEATURES)).astype(np.float32)
    players[..., 4:7] = 0.0
    players[:, 0, 5] = 1.0
    # Synthetic label driven by a single receiver feature.
    labels = (players[:, 0, 7] > 0).astype(np.int64)
    mask = np.ones((n, 6), dtype=bool)
    model = train_model(players[:300], mask[:300], labels[:300], val=(players[300:], mask[300:], labels[300:]), epochs=40, seed=0)
    p = predict(model, players[300:], mask[300:])
    accuracy = ((p > 0.5) == labels[300:]).mean()
    assert accuracy > 0.8


def test_expected_calibration_error():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(y, np.full(4, 0.5)) == 0.0
    assert expected_calibration_error(np.ones(4), np.full(4, 0.25)) == 0.75
