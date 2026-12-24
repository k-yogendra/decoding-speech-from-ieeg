"""Which electrodes respond to any sound, and which respond to speech?

Case-study patient only, because the comparison needs a recording at rest. Music blocks against
rest gives the response to sound, speech against music gives the preference for speech, and two
encoding models ask whether an electrode follows when speech happens or also what kind of sound
it is.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .. import dataset, encoding, models, signals
from ..study import Study
from .cohort import ALPHAS, block_means, speech_preference, timing_fit

REST_SEGMENT = 30.0  # seconds, as long as a film block


def run(study: Study):
    rec = study.recording(study.config.case)
    t_sound, p_sound = sound_response(study, rec)
    t_speech, p_speech = speech_preference(rec)
    table = {
        "channel": rec.channels,
        "t_sound": t_sound,
        "sig_sound": models.fdr(p_sound) & (t_sound > 0),
        "t_speech": t_speech,
        "sig_speech": models.fdr(p_speech) & (t_speech > 0),
        **encoding_models(study, rec),
    }
    study.save_table("case_mapping", pd.DataFrame(table))


def sound_response(study, rec):
    """t-test per channel of high-frequency power in music blocks against 30 s pieces of rest."""
    raw, _ = dataset.load_raw(study.config.case, study.root, task="rest")
    clean = signals.preprocess(raw).reorder_channels(list(rec.channels))
    env, times = signals.band_envelopes(clean, bands={"hfb": signals.BANDS["hfb"]})
    starts = np.arange(0, times[-1] - REST_SEGMENT + 1e-6, REST_SEGMENT)
    pieces = [(times >= a) & (times < a + REST_SEGMENT) for a in starts]
    rest = np.stack([env[0][:, m].mean(1) for m in pieces], axis=1)
    music = block_means(rec)[:, rec.blocks["label"].values == 0]
    return stats.ttest_ind(music, rest, axis=1)


def encoding_models(study, rec):
    c = study.config
    fit = timing_fit(study, rec)
    X, Y, groups, rows = fit["X"], fit["Y"], fit["groups"], fit["rows"]
    phonemes = fit["annotations"]["phonemes"]
    phonetic = encoding.lagged(encoding.phonetic_inputs(rec.times, phonemes), c.n_lags)[rows]
    r_both, alpha_both = encoding.encoding_cv(np.hstack([X, phonetic]), Y, groups, ALPHAS)
    r_timing, r_both = fit["r"].mean(0), r_both.mean(0)
    seeds = range(c.n_shuffles)
    null = np.array(
        study.map(encoding.timing_null, [(X, Y, groups, fit["alpha"], s) for s in seeds])
    )
    p_timing = (1 + (null >= r_timing).sum(0)) / (1 + len(null))
    fixed = (X, Y, groups, alpha_both, rec.times, phonemes, rows, c.n_lags)
    null = np.array(study.map(encoding.phonetic_null, [(*fixed, s) for s in seeds]))
    p_phonetic = (1 + (null >= r_both).sum(0)) / (1 + len(null))
    gain = r_both - r_timing
    tracks = models.fdr(p_timing)
    # The phonetic gain is tested in the channels that follow speech timing, which are chosen
    # without looking at the phonetic model.
    sig_gain = np.zeros(len(gain), bool)
    sig_gain[tracks] = models.fdr(p_phonetic[tracks]) & (gain[tracks] > 0)
    return {
        "r_timing": r_timing,
        "p_timing": p_timing,
        "sig_timing": tracks,
        "gain_phonetic": gain,
        "p_phonetic": p_phonetic,
        "sig_phonetic": sig_gain,
        "sig_phonetic_all": models.fdr(p_phonetic) & (gain > 0),
    }
