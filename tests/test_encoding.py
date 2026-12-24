import numpy as np
import pandas as pd
import pytest

from ieegspeech import anatomy, encoding


def test_phoneme_features():
    features = dict(zip(encoding.PHONETIC, encoding.phoneme_features(["m"])[0], strict=True))
    assert {k for k, v in features.items() if v} == {"nasal", "voiced", "labial"}
    with pytest.raises(ValueError):
        encoding.phoneme_features(["q"])


def test_every_phoneme_is_described_by_known_features():
    for words in encoding.PHONEMES.values():
        assert set(words.split()) <= set(encoding.PHONETIC)


def test_lagged_copies():
    x = np.arange(1, 5, dtype=float)[:, None]
    np.testing.assert_array_equal(
        encoding.lagged(x, 3), [[1, 0, 0], [2, 1, 0], [3, 2, 1], [4, 3, 2]]
    )


def test_timing_inputs():
    times = np.arange(0, 2, 0.1)
    table = pd.DataFrame({"onset": [0.5], "offset": [1.0], "item": ["p"]})
    x = encoding.timing_inputs(
        times, dict.fromkeys(("words", "sentences", "syllables", "phonemes"), table)
    )
    assert x.shape == (20, len(encoding.TIMING))
    assert x[:, 0].sum() == pytest.approx(5, abs=1)
    assert (x[:, 1:].sum(0) == 1).all()


def test_encoding_model_finds_a_delayed_response_and_its_null_does_not():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 400)
    stimulus = (rng.random((1600, 1)) < 0.1).astype(float)
    X = encoding.lagged(stimulus, 6)
    response = X[:, [3]] + 0.3 * rng.normal(size=(1600, 1))
    Y = np.hstack([response, rng.normal(size=(1600, 1))])
    r, alpha = encoding.encoding_cv(X, Y, groups, np.logspace(0, 4, 5))
    assert r.shape == alpha.shape == (4, 2)
    assert r[:, 0].mean() > 0.6
    assert abs(r[:, 1].mean()) < 0.15
    null = encoding.timing_null(X, Y, groups, alpha, seed=0)
    assert abs(null[0]) < 0.2


def test_fixed_penalty_gives_the_same_result():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(300, 5)), rng.normal(size=(300, 3))
    Y[:, 0] += X[:, 0]
    groups = np.repeat(np.arange(3), 100)
    r, alpha = encoding.encoding_cv(X, Y, groups, np.logspace(0, 3, 4))
    again, _ = encoding.encoding_cv(X, Y, groups, None, fixed_alpha=alpha)
    np.testing.assert_allclose(r, again)


def test_moving_electrodes_to_the_template_and_back():
    affine = np.array([[1.1, 0.1, 0, 5], [0, 0.9, 0, -3], [0, 0.05, 1, 2], [0, 0, 0, 1.0]])
    xyz = np.array([[-50.0, 10, 5], [40, -20, 30]])
    template = anatomy.to_template(xyz, affine)
    back = template @ affine[:3, :3].T + affine[:3, 3]
    np.testing.assert_allclose(back, xyz)


def test_area_names():
    assert anatomy.area_of(["superiortemporal", "supramarginal", "insula"]) == [
        "STG",
        "supramarginal",
        "other",
    ]
    assert set(anatomy.AREAS) <= set(anatomy.AREA_OF_LABEL.values())
