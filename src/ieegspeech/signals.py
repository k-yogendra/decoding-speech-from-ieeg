"""From raw recordings to band envelopes, and from envelopes to labelled windows.

The preprocessing follows the dataset paper. It keeps the good surface electrodes, removes mains
noise, subtracts the common average and takes Hilbert envelopes in five frequency bands.
"""

import numpy as np
import pandas as pd
from scipy.signal import decimate

LINE_FREQ = 50
SFREQ = 512  # Hz. Recordings made at 2048 Hz are resampled to this rate first.
ENV_RATE = 64  # Hz, the rate of the envelopes
# HFB is the high-frequency band.
BANDS = {"delta": (1, 4), "theta": (5, 8), "alpha": (8, 12), "beta": (13, 24), "hfb": (60, 120)}


# ------------------------------------------------------------------ signals


def preprocess(raw):
    """Good surface electrodes only, notch at 50 Hz and its multiples, common average reference."""
    clean = raw.copy().pick("ecog", exclude="bads")
    if clean.info["sfreq"] != SFREQ:
        clean.resample(SFREQ, verbose="error")
    clean.notch_filter(np.arange(LINE_FREQ, SFREQ / 2 - 5, LINE_FREQ), verbose="error")
    clean.set_eeg_reference("average", ch_type="ecog", verbose="error")
    return clean


def band_envelopes(clean, bands=BANDS):
    """Log Hilbert amplitude in each band at 64 Hz.

    Returns the envelopes with shape (bands, channels, times) and the times in seconds.
    """
    factor = SFREQ // ENV_RATE
    out = []
    for lo, hi in bands.values():
        band = clean.copy().filter(lo, hi, verbose="error")
        band.apply_hilbert(envelope=True, verbose="error")
        log_amplitude = np.log(band.get_data() + 1e-12)
        out.append(decimate(log_amplitude, factor, ftype="fir", axis=-1, zero_phase=True))
    times = clean.times[::factor][: out[0].shape[-1]]
    return np.stack(out).astype(np.float32), times


# ------------------------------------------------------------------ windows


def sample_labels(times, blocks):
    """Label (1 speech, 0 music, -1 outside the film) and block number of every time point."""
    label = np.full(times.shape, -1)
    block = np.full(times.shape, -1)
    for i, b in blocks.iterrows():
        inside = (times >= b["onset"]) & (times < b["offset"])
        label[inside], block[inside] = b["label"], i
    return label, block


def make_windows(times, blocks, win=1.0, step=0.25):
    """Windows of `win` seconds that lie fully inside one block.

    Returns a table with the first sample, start time, block and label of each window, and the
    window length in samples.
    """
    n = int(round(win / (times[1] - times[0])))
    rows = []
    for i, b in blocks.iterrows():
        t = b["onset"]
        while True:
            s = int(np.searchsorted(times, t))
            if s + n > len(times) or times[s + n - 1] >= b["offset"]:
                break
            rows.append((s, times[s], i, b["label"]))
            t += step
    return pd.DataFrame(rows, columns=["start", "t0", "block", "label"]), n


def cut(env, starts, n):
    """Cut windows out of (bands, channels, times). Returns (windows, bands, channels, n)."""
    idx = np.asarray(starts)[:, None] + np.arange(n)
    return np.ascontiguousarray(env[:, :, idx].transpose(2, 0, 1, 3))


def window_means(env, starts, n):
    """Mean of each envelope over each window, (windows, bands, channels, 1)."""
    total = np.cumsum(np.pad(env.astype(np.float64), ((0, 0), (0, 0), (1, 0))), axis=-1)
    starts = np.asarray(starts)
    means = (total[:, :, starts + n] - total[:, :, starts]) / n
    return means.transpose(2, 0, 1)[..., None].astype(np.float32)


def word_coverage(starts, win, words, lag=0.0, fs=1000):
    """Fraction of each window that is covered by words.

    `lag` moves the window back in time, because the brain responds to a sound about 0.1 s after
    it happens.
    """
    end = max(words["offset"].max(), np.max(starts) + win) + 1
    mask = np.zeros(int(end * fs) + 1, bool)
    for on, off in zip(words["onset"], words["offset"], strict=True):
        mask[int(on * fs) : int(off * fs)] = True
    n = int(round(win * fs))
    first = np.round((np.asarray(starts) - lag) * fs).astype(int)
    return np.array([mask[max(a, 0) : a + n].mean() for a in first])


# ------------------------------------------------------------------ folds


def block_folds(blocks):
    """Six folds over whole blocks.

    The film alternates M1 S1 M2 S2 ... S6 M7. Fold k tests on the pair (Mk, Sk), and M7 joins the
    last pair, so every block is tested once. The pair before the test pair is held out from
    training to choose settings and to stop training. The first fold uses the last pair.
    """
    music = blocks.index[blocks["label"] == 0].tolist()
    speech = blocks.index[blocks["label"] == 1].tolist()
    pairs = [[m, s] for m, s in zip(music, speech, strict=False)]
    pairs[-1].append(music[-1])
    return _with_previous_as_validation(pairs, blocks.index)


def speech_block_folds(blocks):
    """One fold per speech block, validated on the speech block before it."""
    speech = blocks.index[blocks["label"] == 1]
    return _with_previous_as_validation([[b] for b in speech], speech)


def random_window_folds(n, k=6, seed=0):
    """Folds that split single windows at random. Used only to measure how much this inflates
    the score. Pass `np.arange(n)` as the groups."""
    parts = np.array_split(np.random.default_rng(seed).permutation(n), k)
    return _with_previous_as_validation([p.tolist() for p in parts], range(n))


def _with_previous_as_validation(tests, everything):
    folds = []
    for k, test in enumerate(tests):
        val = tests[k - 1]
        used = set(test) | set(val)
        folds.append({"train": [i for i in everything if i not in used], "val": val, "test": test})
    return folds
