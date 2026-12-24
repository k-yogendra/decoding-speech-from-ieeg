"""Choose the size, learning rate and weight decay of the networks by validation loss only."""

import numpy as np

from .. import models, signals
from ..study import Study

CANDIDATES = {
    "cnn, lr 1e-3, 16 filters": ("cnn", 1e-3, 1e-2, (16, 32)),
    "cnn, lr 3e-4, 16 filters": ("cnn", 3e-4, 1e-2, (16, 32)),
    "cnn, lr 3e-4, 8 filters": ("cnn", 3e-4, 1e-2, (8, 16)),
    "cnn, lr 3e-4, 8 filters, weight decay 0.1": ("cnn", 3e-4, 1e-1, (8, 16)),
    "lstm, lr 1e-3, 32 units": ("lstm", 1e-3, 1e-2, (32, 32)),
    "lstm, lr 3e-4, 32 units": ("lstm", 3e-4, 1e-2, (32, 32)),
    "lstm, lr 3e-4, 16 units": ("lstm", 3e-4, 1e-2, (16, 16)),
}


def run(study: Study):
    c = study.config
    rec = study.recording(c.case)
    w, n = rec.windows(c.win, c.step)
    X = signals.cut(rec.env, w["start"].values, n)
    y, groups = w["label"].values, w["block"].values
    jobs, names = [], []
    for setting, (arch, lr, decay, size) in CANDIDATES.items():
        for k, fold in enumerate(signals.block_folds(rec.blocks)):
            names.append({"setting": setting, "fold": k + 1})
            jobs.append((X, y, groups, fold, arch, lr, decay, size))
    found = study.map(_validation_loss, jobs)
    rows = [{**a, "val_loss": loss} for a, loss in zip(names, found, strict=True)]
    study.save_table("network_settings", rows)


def _validation_loss(X, y, groups, fold, arch, lr, decay, size):
    """Lowest validation loss of one fold. The test blocks are never read."""
    tr, va = (np.isin(groups, fold[part]) for part in ("train", "val"))
    Xtr, Xva = models.scale_by_train(X[tr], X[va])
    _, record = models.fit_net(
        Xtr, y[tr], Xva, y[va], Xva[:1], arch=arch, lr=lr, weight_decay=decay, size=size
    )
    return min(record["val_loss"])
