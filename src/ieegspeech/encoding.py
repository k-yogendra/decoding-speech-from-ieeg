"""Encoding models that predict high-frequency power from the speech in the film.

The film's audio is not public, so the inputs come from the published word, syllable, sentence and
phoneme timings. The timing model only knows when speech happens. The phonetic model also knows
what kind of sound each phoneme is. Both are ridge regressions on the last 0.4 s of speech.
"""

import numpy as np

from .models import rotate_within_groups

TIMING = ("speech on", "sentence onset", "syllable onset", "phoneme onset")
PHONETIC = (
    "plosive",
    "fricative",
    "nasal",
    "approximant",
    "vowel",
    "voiced",
    "labial",
    "coronal",
    "dorsal",
    "high",
    "mid",
    "low",
    "front",
    "back",
    "diphthong",
)

# Dutch phonemes as written in the annotations (IPA). All vowels are voiced, so "voiced" marks
# consonants only. The glottal h has no place of articulation.
PHONEMES = {
    "p": "plosive labial",
    "b": "plosive voiced labial",
    "t": "plosive coronal",
    "d": "plosive voiced coronal",
    "k": "plosive dorsal",
    "c": "plosive dorsal",
    "f": "fricative labial",
    "v": "fricative voiced labial",
    "s": "fricative coronal",
    "z": "fricative voiced coronal",
    "χ": "fricative dorsal",
    "x": "fricative dorsal",
    "h": "fricative voiced",
    "m": "nasal voiced labial",
    "n": "nasal voiced coronal",
    "ŋ": "nasal voiced dorsal",
    "l": "approximant voiced coronal",
    "r": "approximant voiced coronal",
    "j": "approximant voiced dorsal",
    "w": "approximant voiced labial",
    "i": "vowel high front",
    "ɪ": "vowel high front",
    "y": "vowel high front",
    "ʏ": "vowel high front",
    "u": "vowel high back",
    "e": "vowel mid front",
    "ɛ": "vowel mid front",
    "ø": "vowel mid front",
    "o": "vowel mid back",
    "ɔ": "vowel mid back",
    "ə": "vowel mid",
    "a": "vowel low",
    "ɑ": "vowel low back",
    **{d: "vowel diphthong" for d in ("ɛi", "ɛɪ", "œy", "œʏ", "ɑu", "ai", "oj", "iu")},
}


# ------------------------------------------------------------------ inputs


def phoneme_features(items):
    """Binary matrix (phonemes, features) for a sequence of phoneme symbols."""
    unknown = sorted(set(items) - set(PHONEMES))
    if unknown:
        raise ValueError(f"no features defined for {unknown}")
    return np.array([[f in PHONEMES[p].split() for f in PHONETIC] for p in items], dtype=float)


def _boxcars(times, onsets, offsets, weights=None):
    """1 (or a row of weights) while each interval lasts, on the grid `times`."""
    weights = np.ones((len(onsets), 1)) if weights is None else weights
    x = np.zeros((len(times), weights.shape[1]))
    first = np.searchsorted(times, onsets)
    last = np.maximum(np.searchsorted(times, offsets), first + 1)
    for a, b, w in zip(first, last, weights, strict=True):
        x[a:b] = np.maximum(x[a:b], w)
    return x


def _impulses(times, onsets):
    x = np.zeros((len(times), 1))
    idx = np.searchsorted(times, onsets)
    x[idx[idx < len(times)], 0] = 1.0
    return x


def timing_inputs(times, annotations):
    """The four timing inputs on the grid `times`."""
    words = annotations["words"]
    return np.hstack(
        [
            _boxcars(times, words["onset"].values, words["offset"].values),
            _impulses(times, annotations["sentences"]["onset"].values),
            _impulses(times, annotations["syllables"]["onset"].values),
            _impulses(times, annotations["phonemes"]["onset"].values),
        ]
    )


def phonetic_inputs(times, phonemes, items=None):
    """The fifteen phonetic inputs. `items` can replace the phoneme symbols, for the null."""
    items = phonemes["item"].values if items is None else items
    onsets, offsets = phonemes["onset"].values, phonemes["offset"].values
    return _boxcars(times, onsets, offsets, phoneme_features(items))


def lagged(x, n_lags):
    """Copies of every column delayed by 0 to n_lags - 1 samples."""
    out = np.zeros((x.shape[0], x.shape[1] * n_lags))
    for k in range(n_lags):
        out[k:, k * x.shape[1] : (k + 1) * x.shape[1]] = x[: x.shape[0] - k]
    return out


# ------------------------------------------------------------------ ridge regression


def _ridge_predict(Xtr, Ytr, Xte, alphas):
    """Predictions for every penalty at once, (alphas, test samples, targets).

    One eigendecomposition of the covariance of the inputs serves all penalties and targets.
    """
    mx, sx, my = Xtr.mean(0), Xtr.std(0) + 1e-8, Ytr.mean(0)
    Z = (Xtr - mx) / sx
    w, V = np.linalg.eigh(Z.T @ Z)
    projected = V.T @ (Z.T @ (Ytr - my))
    Zte = ((Xte - mx) / sx) @ V
    return np.stack([Zte @ (projected / (w + a)[:, None]) + my for a in alphas])


def _correlation(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A**2).sum(0) * (B**2).sum(0) + 1e-12)


def encoding_cv(X, Y, groups, alphas, fixed_alpha=None):
    """Leave-one-block-out ridge regression for all targets (columns of Y).

    The penalty is chosen per target inside the training blocks, unless `fixed_alpha` with shape
    (folds, targets) is given. Returns the test correlation and the penalty per fold and target.
    """
    blocks = np.unique(groups)
    r, used = np.zeros((2, len(blocks), Y.shape[1]))
    for k, b in enumerate(blocks):
        tr, te = groups != b, groups == b
        if fixed_alpha is None:
            inner = np.zeros((len(alphas), Y.shape[1]))
            for b2 in blocks[blocks != b]:
                fit, check = tr & (groups != b2), groups == b2
                predictions = _ridge_predict(X[fit], Y[fit], X[check], alphas)
                inner += np.stack([_correlation(p, Y[check]) for p in predictions])
            best = np.asarray(alphas)[np.argmax(inner, axis=0)]
        else:
            best = fixed_alpha[k]
        unique = np.unique(best)
        predictions = _ridge_predict(X[tr], Y[tr], X[te], unique)
        chosen = predictions[np.searchsorted(unique, best), :, np.arange(Y.shape[1])].T
        r[k], used[k] = _correlation(chosen, Y[te]), best
    return r, used


# ------------------------------------------------------------------ null distributions


def timing_null(X, Y, groups, alpha, seed):
    """Mean test correlation after rotating the brain signal in time inside each block."""
    rotated = rotate_within_groups(Y, groups, np.random.default_rng(seed))
    return encoding_cv(X, rotated, groups, None, fixed_alpha=alpha)[0].mean(0)


def phonetic_null(X_timing, Y, groups, alpha, times, phonemes, rows, n_lags, seed):
    """Mean test correlation after shuffling the phoneme symbols between phonemes.

    The timing stays real, so a gain over this null is about the kind of sound."""
    items = np.random.default_rng(seed).permutation(phonemes["item"].values)
    X_phonetic = lagged(phonetic_inputs(times, phonemes, items), n_lags)[rows]
    X = np.hstack([X_timing, X_phonetic])
    return encoding_cv(X, Y, groups, None, fixed_alpha=alpha)[0].mean(0)
