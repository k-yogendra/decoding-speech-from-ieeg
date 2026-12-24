"""Speech against pauses inside the speech blocks.

Both classes come from the same blocks and the same scenes, so neither the picture nor the type of
block can help the decoder.
"""

import numpy as np

from .. import models, signals


def pause_windows(config, rec, words):
    """Short windows that are mostly filled by words, or that no word touches."""
    speech_blocks = rec.blocks[rec.blocks["label"] == 1]
    w, n = rec.windows(config.pause_win, config.pause_step, speech_blocks)
    cover = signals.word_coverage(w["t0"].values, config.pause_win, words, lag=config.lag)
    keep = (cover >= config.min_cover) | (cover == 0)
    X = signals.window_means(rec.env, w["start"].values[keep], n)
    y = (cover[keep] >= config.min_cover).astype(int)
    return X, y, w["block"].values[keep], signals.speech_block_folds(rec.blocks)


def pause_scores(X, y, groups, folds, seed=None):
    """AUC inside each held-out block, averaged. A seed rotates the labels in time first."""
    if seed is not None:
        y = models.rotate_within_groups(y, groups, np.random.default_rng(seed))
    p, _ = models.cross_validate(X, y, groups, folds)
    return models.auc_within_groups(y, p, groups)
