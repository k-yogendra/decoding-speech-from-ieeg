"""One patient in detail.

Compares three decoders, measures how much a careless split inflates the score, and asks how long
a window has to be, which bands and electrodes carry the information, and whether the decoders
follow the speech itself. The patient has grids over temporal, frontal, parietal and occipital
cortex.
"""

import numpy as np

from .. import dataset, models, signals
from ..study import CASE_REGIONS, Study
from .pauses import pause_scores, pause_windows


def run(study: Study):
    c = study.config
    rec = study.recording(c.case)
    w, n = rec.windows(c.win, c.step)
    X = signals.cut(rec.env, w["start"].values, n)
    Xm = X.mean(-1, keepdims=True)
    y, groups = w["label"].values, w["block"].values
    folds = signals.block_folds(rec.blocks)
    region = channel_regions(study, rec.channels)

    decoders(study, rec, w, X, y, groups, folds)
    splits(study, X, Xm, y, groups, folds)
    window_lengths(study, rec, folds)
    bands(study, Xm, y, groups, folds)
    regions(study, Xm, y, groups, folds, region)
    electrodes(study, rec, X, Xm, y, groups, folds, region)
    pauses(study, rec, region)
    permutation(study, Xm, groups, folds, rec.blocks)


def channel_regions(study, channels):
    table = dataset.load_raw(study.config.case, study.root)[1]
    of_grid = {grid: name for name, grids in CASE_REGIONS.items() for grid in grids}
    return table.loc[channels, "group"].map(of_grid).values


def _cv_scores(X, y, groups, folds):
    return models.scores(y, models.cross_validate(X, y, groups, folds)[0])


def _score_rows(names, jobs, results):
    return [
        {**name, **models.scores(job[1], p)}
        for name, job, (p, _) in zip(names, jobs, results, strict=True)
    ]


def decoders(study, rec, w, X, y, groups, folds):
    """Logistic regression, CNN and LSTM on held-out blocks."""
    seeds = study.config.seeds
    jobs = [("logreg", 0)] + [(d, s) for d in ("cnn", "lstm") for s in seeds]
    results = study.cross_validate([(X, y, groups, folds, d, s) for d, s in jobs])
    rows, curves, predictions = [], [], {}
    for (decoder, seed), (p, records) in zip(jobs, results, strict=True):
        row = {"decoder": decoder, "seed": seed, **models.scores(y, p)}
        row["blocks_correct"] = models.blocks_correct(p, groups, rec.blocks["label"])
        for k, fold in enumerate(folds):
            te = np.isin(groups, fold["test"])
            row[f"fold{k + 1}_bal_acc"] = models.scores(y[te], p[te])["bal_acc"]
        rows.append(row)
        predictions.setdefault(decoder, []).append(p)
        for k, r in enumerate(records):
            for epoch, (a, b) in enumerate(
                zip(r.get("train_loss", ()), r.get("val_loss", ()), strict=True)
            ):
                curves.append((decoder, seed, k + 1, epoch, a, b))
    study.save_table("case_decoders", rows)
    columns = ["decoder", "seed", "fold", "epoch", "train_loss", "val_loss"]
    study.save_table("case_training", [dict(zip(columns, v, strict=True)) for v in curves])
    words = study.annotation(rec.blocks)
    cover = signals.word_coverage(w["t0"].values, study.config.win, words, lag=study.config.lag)
    table = w[["t0", "block", "label"]].assign(word_cover=cover)
    for decoder, p in predictions.items():
        table[decoder] = np.mean(p, axis=0)
    study.save_table("case_predictions", table)


def splits(study, X, Xm, y, groups, folds):
    """The same decoders with whole blocks held out, and with single windows held out."""
    single = np.arange(len(y))
    random_folds = signals.random_window_folds(len(y))
    jobs, names = [], []
    for split, g, f in (("block", groups, folds), ("random", single, random_folds)):
        for decoder, data in (("logreg", Xm), ("cnn", X)):
            names.append({"split": split, "decoder": decoder})
            jobs.append((data, y, g, f, decoder))
    study.save_table("case_splits", _score_rows(names, jobs, study.cross_validate(jobs)))


def window_lengths(study, rec, folds):
    jobs, names = [], []
    for win in study.config.win_lengths:
        w, n = rec.windows(win, study.config.step)
        X = signals.cut(rec.env, w["start"].values, n)
        y, g = w["label"].values, w["block"].values
        for decoder, data in (("logreg", X.mean(-1, keepdims=True)), ("cnn", X)):
            names.append({"win": win, "decoder": decoder, "n_windows": len(y)})
            jobs.append((data, y, g, folds, decoder))
    study.save_table("case_windows", _score_rows(names, jobs, study.cross_validate(jobs)))


def bands(study, Xm, y, groups, folds):
    names = list(signals.BANDS)
    sets = {name: [i] for i, name in enumerate(names)}
    sets["all but hfb"] = [i for i, name in enumerate(names) if name != "hfb"]
    sets["all"] = list(range(len(names)))
    rows = [{"bands": k, **_cv_scores(Xm[:, v], y, groups, folds)} for k, v in sets.items()]
    study.save_table("case_bands", rows)


def regions(study, Xm, y, groups, folds, region):
    """One region at a time, and random sets of 8 channels so that regions compare at equal size."""
    names = [{"region": "all", "draw": -1, "n_channels": len(region)}]
    picks = [np.arange(len(region))]
    for name in CASE_REGIONS:
        idx = np.where(region == name)[0]
        names.append({"region": name, "draw": -1, "n_channels": len(idx)})
        picks.append(idx)
    rng = np.random.default_rng(0)
    for name in ("temporal", "parietal"):
        idx = np.where(region == name)[0]
        size = min(8, len(idx))
        for draw in range(study.config.n_draws):
            names.append({"region": name, "draw": draw, "n_channels": size})
            picks.append(rng.choice(idx, size, replace=False))
    found = study.map(_cv_scores, [(Xm[:, :, i], y, groups, folds) for i in picks])
    study.save_table("case_regions", [{**a, **b} for a, b in zip(names, found, strict=True)])


def electrodes(study, rec, X, Xm, y, groups, folds, region):
    """Each electrode alone, and the loss in AUC when it is hidden from the trained CNN."""
    alone = [_cv_scores(Xm[:, :, [i]], y, groups, folds) for i in range(len(rec.channels))]
    drops = np.array(study.map(_occlusion, [(X, y, groups, f, region) for f in folds])).mean(0)
    n = len(rec.channels)
    rows = [
        {"channel": ch, "region": region[i], **alone[i], "cnn_auc_drop": drops[i]}
        for i, ch in enumerate(rec.channels)
    ]
    study.save_table("case_electrodes", rows)
    rows = [{"region": r, "cnn_auc_drop": drops[n + k]} for k, r in enumerate(CASE_REGIONS)]
    study.save_table("case_occlusion", rows)


def _occlusion(X, y, groups, fold, region):
    """Drop in test AUC of one fold's CNN after setting channels to their training mean."""
    tr, va, te = (np.isin(groups, fold[part]) for part in ("train", "val", "test"))
    Xtr, Xva, Xte = models.scale_by_train(X[tr], X[va], X[te])
    _, settings = models.DECODERS["cnn"]
    p, record = models.fit_net(Xtr, y[tr], Xva, y[va], Xte, keep_model=True, **settings)
    full = models.scores(y[te], p)["auc"]
    hidden = [np.array([i]) for i in range(len(region))]
    hidden += [np.where(region == name)[0] for name in CASE_REGIONS]
    drops = []
    for idx in hidden:
        Xo = Xte.copy()
        Xo[:, :, idx] = 0
        drops.append(full - models.scores(y[te], models.predict_net(record["model"], Xo))["auc"])
    return drops


def pauses(study, rec, region):
    """Speech against pauses inside the speech blocks, for all, temporal and occipital channels."""
    X, y, groups, folds = pause_windows(study.config, rec, study.annotation(rec.blocks))
    sets = {
        "all": np.ones(len(region), bool),
        "temporal": region == "temporal",
        "occipital": region == "occipital",
    }
    seeds = range(study.config.n_rotations)
    rows, nulls = [], []
    for name, keep in sets.items():
        observed = pause_scores(X[:, :, keep], y, groups, folds)
        null = study.map(pause_scores, [(X[:, :, keep], y, groups, folds, s) for s in seeds])
        nulls.append(null)
        rows.append(
            {
                "channels": name,
                "auc": observed,
                "null_mean": np.mean(null),
                "null_95": np.quantile(null, 0.95),
                "p": models.permutation_p(observed, null),
                "n_speech": int(y.sum()),
                "n_pause": int((y == 0).sum()),
            }
        )
    study.save_table("case_pauses", rows)
    study.save_arrays("case_pause_null", channels=np.array(list(sets)), null=np.array(nulls))


def permutation(study, Xm, groups, folds, blocks):
    """Score every way of calling 6 of the 13 blocks speech."""
    labelings = relabelings(study.config, blocks)
    found = study.map(_cv_scores, [(Xm, lab[groups], groups, folds) for lab in labelings])
    real = (labelings == blocks["label"].values).all(1)
    rows = [{"real": r, **f} for r, f in zip(real, found, strict=True)]
    study.save_table("case_permutation", rows)


def relabelings(config, blocks):
    """All relabelings, or a random subset that contains the real labels."""
    every = models.block_relabelings(len(blocks), int(blocks["label"].sum()))
    if config.n_relabelings is None:
        return every
    real = (every == blocks["label"].values).all(1)
    others = np.random.default_rng(0).permutation(np.where(~real)[0])
    return every[np.r_[np.where(real)[0], others[: config.n_relabelings - 1]]]
