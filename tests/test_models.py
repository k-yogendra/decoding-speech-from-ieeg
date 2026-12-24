import numpy as np
import pytest

from ieegspeech import models, signals


def fake_windows(n_blocks=6, per_block=30, signal=1.5, drift=0.0, seed=0):
    """Windows in blocks. Channel 0 carries the label, and `drift` gives each block its own mark."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_blocks), per_block)
    y = groups % 2
    X = rng.normal(size=(len(y), 2, 4, 16)).astype(np.float32)
    X[:, 0, 0] += signal * y[:, None]
    X += drift * rng.normal(size=(n_blocks, 2, 4, 1)).astype(np.float32)[groups]
    return X, y, groups


def folds_of(n_blocks=6):
    pairs = [[b, b + 1] for b in range(0, n_blocks, 2)]
    return [
        {
            "test": pairs[k],
            "val": pairs[k - 1],
            "train": [b for b in range(n_blocks) if b not in pairs[k] + pairs[k - 1]],
        }
        for k in range(len(pairs))
    ]


@pytest.mark.parametrize("decoder", ["logreg", "cnn", "lstm"])
def test_every_decoder_finds_a_clear_signal(decoder):
    X, y, groups = fake_windows()
    p, records = models.cross_validate(X, y, groups, folds_of(), decoder)
    assert not np.isnan(p).any()
    assert len(records) == 3
    # The networks stop early on this little data, so only their ranking is checked
    assert models.scores(y, p)["auc"] > 0.9


def test_blocks_expose_what_a_random_split_hides():
    """Without any signal, block marks let a random split look perfect. A block split stays low."""
    X, y, groups = fake_windows(signal=0, drift=2.0)
    by_block = models.scores(y, models.cross_validate(X, y, groups, folds_of())[0])
    single = np.arange(len(y))
    p, _ = models.cross_validate(X, y, single, signals.random_window_folds(len(y)))
    assert models.scores(y, p)["bal_acc"] > 0.95
    assert by_block["bal_acc"] < 0.75


def test_scaling_uses_the_training_windows_only():
    X, *_ = fake_windows()
    train, test = models.scale_by_train(X[:50], X[50:] + 100)
    np.testing.assert_allclose(train.mean(axis=(0, 3)), 0, atol=1e-4)
    np.testing.assert_allclose(train.std(axis=(0, 3)), 1, atol=1e-3)
    assert test.mean() > 50


def test_networks_repeat_with_the_same_seed():
    X, y, groups = fake_windows(per_block=10)
    runs = [models.cross_validate(X, y, groups, folds_of(), "cnn", seed=s)[0] for s in (1, 1, 2)]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert np.abs(runs[0] - runs[2]).max() > 0


def test_auc_within_groups_ignores_the_bias_of_each_model():
    y = np.array([0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1])
    p = np.array([0.8, 0.9, 0.1, 0.2])  # right in both groups, but on different levels
    assert models.auc_within_groups(y, p, groups) == 1
    assert models.scores(y, p)["auc"] < 1


def test_blocks_correct_averages_the_windows():
    p = np.array([0.9, 0.4, 0.1, 0.2, 0.6, 0.7])
    assert models.blocks_correct(p, np.repeat([0, 1, 2], 2), [1, 0, 0]) == 2


def test_block_relabelings_are_all_ways_to_choose_six_of_thirteen():
    labelings = models.block_relabelings()
    assert labelings.shape == (1716, 13)
    assert (labelings.sum(1) == 6).all()
    assert len(np.unique(labelings, axis=0)) == 1716


def test_rotation_keeps_the_values_of_each_group():
    groups = np.repeat([0, 1], 50)
    values = np.arange(100)
    out = models.rotate_within_groups(values, groups, np.random.default_rng(0))
    assert (out != values).all()
    for g in (0, 1):
        assert sorted(out[groups == g]) == sorted(values[groups == g])


def test_permutation_p_and_fdr():
    assert models.permutation_p(1.0, np.zeros(199)) == pytest.approx(1 / 200)
    assert models.permutation_p(0.0, np.zeros(199)) == 1
    # The textbook step-up rule accepts 0.03 here because a larger p-value passes
    np.testing.assert_array_equal(
        models.fdr([0.001, 0.03, 0.035, 0.9], q=0.05), [True, True, True, False]
    )
    assert not models.fdr([0.2, 0.9]).any()


@pytest.mark.parametrize("arch", ["cnn", "lstm"])
def test_one_window_gets_the_same_prediction_as_in_a_batch(arch):
    X = np.random.default_rng(0).normal(size=(4, 2, 3, 32)).astype(np.float32)
    model = models.NETWORKS[arch](6)
    together = models.predict_net(model, X)
    alone = [models.predict_net(model, X[[i]]).item() for i in range(len(X))]
    np.testing.assert_allclose(alone, together, atol=1e-6)
