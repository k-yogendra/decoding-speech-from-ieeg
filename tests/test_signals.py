import numpy as np
import pandas as pd
import pytest

from ieegspeech import dataset, signals


@pytest.fixture
def blocks():
    onset = 1 + 30.0 * np.arange(13)
    label = np.arange(13) % 2
    return pd.DataFrame({"onset": onset, "offset": onset + 30, "label": label})


@pytest.fixture
def times():
    return np.arange(0, 392, 1 / signals.ENV_RATE)


def test_windows_stay_inside_one_block(times, blocks):
    w, n = signals.make_windows(times, blocks, win=1.0, step=0.25)
    end = times[w["start"] + n - 1]
    assert n == 64
    assert (w["t0"].values >= blocks["onset"].values[w["block"]]).all()
    assert (end < blocks["offset"].values[w["block"]]).all()
    assert (w["label"].values == blocks["label"].values[w["block"]]).all()
    assert w.groupby("block").size().nunique() == 1


def test_window_means_match_the_cut_windows(times):
    env = np.random.default_rng(0).normal(size=(2, 3, len(times))).astype(np.float32)
    starts = np.array([0, 10, 500])
    whole = signals.cut(env, starts, 64)
    assert whole.shape == (3, 2, 3, 64)
    np.testing.assert_allclose(
        signals.window_means(env, starts, 64), whole.mean(-1, keepdims=True), atol=1e-5
    )


def test_folds_test_every_block_once_and_never_train_on_it(blocks):
    folds = signals.block_folds(blocks)
    assert len(folds) == 6
    assert sorted(b for f in folds for b in f["test"]) == list(range(13))
    for f in folds:
        parts = [set(f[k]) for k in ("train", "val", "test")]
        assert set().union(*parts) == set(range(13))
        assert sum(len(p) for p in parts) == 13
        assert {blocks["label"][b] for b in f["test"]} == {0, 1}


def test_random_folds_split_single_windows():
    folds = signals.random_window_folds(100)
    assert sorted(i for f in folds for i in f["test"]) == list(range(100))
    assert all(not set(f["train"]) & set(f["test"] + f["val"]) for f in folds)


def test_word_coverage():
    words = pd.DataFrame({"onset": [1.0], "offset": [1.5]})
    cover = signals.word_coverage([0.0, 1.0, 1.25, 3.0], 0.5, words)
    np.testing.assert_allclose(cover, [0, 1, 0.5, 0], atol=0.01)
    # With a lag of 0.1 s the brain at 1.1 s is compared with the sound at 1.0 s
    np.testing.assert_allclose(signals.word_coverage([1.1], 0.5, words, lag=0.1), [1], atol=0.01)


def test_loading_sets_types_bad_channels_and_run_number(data_folder):
    root = data_folder / dataset.DATASET
    raw, channels = dataset.load_raw("02", root)  # stored as run 2
    assert raw.info["bads"] == ["T9"]
    assert set(raw.get_channel_types()) == {"ecog", "emg", "misc"}
    assert channels.loc["Oc1", "group"] == "Oc"
    blocks = dataset.load_blocks("02", root)
    assert list(blocks["name"][:3]) == ["M1", "S1", "M2"]
    words = dataset.load_annotation(blocks, root)
    in_speech = [
        blocks["label"][(blocks["onset"] <= t) & (t < blocks["offset"])].item()
        for t in words["onset"]
    ]
    assert all(in_speech)


def test_preprocessing_drops_bad_channels_and_the_common_signal(data_folder):
    raw, _ = dataset.load_raw("20", data_folder / dataset.DATASET)
    clean = signals.preprocess(raw)
    assert "T9" not in clean.ch_names and "EMG1" not in clean.ch_names
    data = clean.get_data()
    assert np.abs(data.mean(0)).max() < 1e-6 * np.abs(data).max()


def test_envelope_follows_the_amplitude_of_its_band(data_folder):
    raw, _ = dataset.load_raw("20", data_folder / dataset.DATASET)
    t = raw.times
    amplitude = np.where(t < t[-1] / 2, 1e-5, 4e-5)
    raw = raw.pick(raw.ch_names[:2])
    raw._data[0] = amplitude * np.sin(2 * np.pi * 90 * t)
    raw._data[1] = amplitude[::-1] * np.sin(2 * np.pi * 10 * t)
    env, times = signals.band_envelopes(raw)
    early, late = (times > 5) & (times < 30), (times > 50) & (times < 70)
    step = env[:, :, late].mean(-1) - env[:, :, early].mean(-1)
    names = list(signals.BANDS)
    assert step[names.index("hfb"), 0] == pytest.approx(np.log(4), abs=0.05)
    assert step[names.index("alpha"), 1] == pytest.approx(-np.log(4), abs=0.05)
    assert times[1] - times[0] == pytest.approx(1 / signals.ENV_RATE)


def test_faster_recordings_are_brought_to_the_common_rate(data_folder):
    raw, _ = dataset.load_raw("20", data_folder / dataset.DATASET)
    faster = raw.copy().crop(0, 10).resample(2048)
    clean = signals.preprocess(faster)
    assert clean.info["sfreq"] == signals.SFREQ
