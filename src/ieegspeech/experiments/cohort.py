"""The same decoder in every patient.

Runs the block-wise cross-validation of the case study in all patients, trains the two networks,
repeats the random split, tests speech against pauses, and measures every single electrode.
"""

import numpy as np
from scipy import stats

from .. import encoding, models, signals
from ..study import Study
from .case import relabelings
from .pauses import pause_scores, pause_windows


def run(study: Study):
    patients = study.config.patients
    study.map(_prepare, [(study, s) for s in patients])
    decoders(study, patients)
    pauses(study, patients)
    electrodes(study, patients)
    permutation(study, patients)


def _prepare(study, sub):
    study.recording(sub)


def decoders(study, patients):
    """Block-wise scores of the three decoders, and the random split for the linear one."""
    seed = study.config.seeds[0]
    rows, traces = [], []
    for sub in patients:
        rec = study.recording(sub)
        w, n = rec.windows(study.config.win, study.config.step)
        X = signals.cut(rec.env, w["start"].values, n)
        Xm = X.mean(-1, keepdims=True)
        y, g = w["label"].values, w["block"].values
        folds = signals.block_folds(rec.blocks)
        names = [(d, "block") for d in models.DECODERS] + [("logreg", "random")]
        jobs = [(X if d != "logreg" else Xm, y, g, folds, d, seed) for d in models.DECODERS]
        jobs.append((Xm, y, np.arange(len(y)), signals.random_window_folds(len(y)), "logreg"))
        for (decoder, split), (p, _) in zip(names, study.cross_validate(jobs), strict=True):
            row = {"patient": sub, "n_channels": len(rec.channels), "decoder": decoder}
            row |= {"split": split, **models.scores(y, p)}
            row["blocks_correct"] = models.blocks_correct(p, g, rec.blocks["label"])
            rows.append(row)
            if (decoder, split) == ("logreg", "block"):
                film_time = w["t0"].values - rec.blocks["onset"].iloc[0]
                traces.append(np.interp(_film_grid(study), film_time, p))
        print(f"  sub-{sub} done", flush=True)
    study.save_table("cohort_decoders", rows)
    study.save_arrays(
        "cohort_traces",
        patients=np.array(patients),
        time=_film_grid(study) + study.config.win / 2,
        p=np.array(traces, dtype=np.float32),
    )


def _film_grid(study):
    """Window start times on the clock of the film, so that patients can be compared."""
    return np.arange(0, 390 - study.config.win, study.config.step)


def pauses(study, patients):
    c = study.config
    jobs = [(study, s, seed) for s in patients for seed in (None, *range(c.n_rotations))]
    found = np.reshape(study.map(_pause_job, jobs), (len(patients), -1))
    rows = [
        {
            "patient": sub,
            "auc": row[0],
            "null_mean": row[1:].mean(),
            "null_95": np.quantile(row[1:], 0.95),
            "p": models.permutation_p(row[0], row[1:]),
        }
        for sub, row in zip(patients, found, strict=True)
    ]
    passed = models.fdr([row["p"] for row in rows])
    rows = [{**row, "sig": sig} for row, sig in zip(rows, passed, strict=True)]
    study.save_table("cohort_pauses", rows)


def _pause_job(study, sub, seed):
    rec = study.recording(sub)
    X, y, groups, folds = pause_windows(study.config, rec, study.annotation(rec.blocks))
    return pause_scores(X, y, groups, folds, seed)


def electrodes(study, patients):
    """Every electrode on its own, in all patients."""
    found = study.map(_electrode_job, [(study, sub) for sub in patients])
    study.save_table("cohort_electrodes", [row for rows in found for row in rows])


def _electrode_job(study, sub):
    """Three measures per electrode.

    `auc` decodes speech against music from the electrode's five bands. `t_speech` compares its
    high-frequency power in speech and music blocks. `r_timing` is the test correlation of the
    timing model inside speech blocks.
    """
    rec = study.recording(sub)
    X, y, groups = rec.means(study.config.win, study.config.step)
    folds = signals.block_folds(rec.blocks)
    t_speech = speech_preference(rec)[0]
    r_timing = timing_fit(study, rec)["r"].mean(0)
    rows = []
    for i, channel in enumerate(rec.channels):
        p, _ = models.cross_validate(X[:, :, [i]], y, groups, folds)
        rows.append(
            {
                "patient": sub,
                "channel": channel,
                **models.scores(y, p),
                "t_speech": t_speech[i],
                "r_timing": r_timing[i],
            }
        )
    return rows


def block_means(rec, band="hfb"):
    """Mean log power of each channel in each block, (channels, blocks)."""
    _, block = signals.sample_labels(rec.times, rec.blocks)
    env = rec.env[list(signals.BANDS).index(band)]
    return np.stack([env[:, block == i].mean(-1) for i in rec.blocks.index], axis=1)


def speech_preference(rec):
    """t-test per channel of high-frequency power in speech blocks against music blocks."""
    means, speech = block_means(rec), rec.blocks["label"].values == 1
    return stats.ttest_ind(means[:, speech], means[:, ~speech], axis=1)


ALPHAS = np.logspace(0, 8, 17)


def timing_fit(study, rec):
    """The timing model of every channel, with its inputs for later use."""
    from mne.filter import filter_data

    c = study.config
    levels = ("words", "sentences", "syllables", "phonemes")
    annotations = {level: study.annotation(rec.blocks, level) for level in levels}
    label, block = signals.sample_labels(rec.times, rec.blocks)
    rows = label == 1
    hfb = rec.env[list(signals.BANDS).index("hfb")].astype(float)
    Y = filter_data(hfb, signals.ENV_RATE, None, c.lowpass, verbose=False).T[rows]
    X = encoding.lagged(encoding.timing_inputs(rec.times, annotations), c.n_lags)[rows]
    r, alpha = encoding.encoding_cv(X, Y, block[rows], ALPHAS)
    out = {"X": X, "Y": Y, "groups": block[rows], "rows": rows, "annotations": annotations}
    return {**out, "r": r, "alpha": alpha}


def permutation(study, patients):
    """Score every relabeling of the blocks in every patient.

    All patients saw the same film, so one relabeling applies to all of them. This gives an exact
    test of the average score over patients as well as one per patient.
    """
    first = study.recording(patients[0])
    labelings = relabelings(study.config, first.blocks)
    chunks = np.array_split(np.arange(len(labelings)), max(1, len(labelings) // 60))
    jobs = [(study, sub, labelings[idx]) for sub in patients for idx in chunks]
    found = study.map(_relabel_job, jobs)
    k = len(chunks)
    scores = np.array([np.concatenate(found[i * k : (i + 1) * k]) for i in range(len(patients))])
    real = (labelings == first.blocks["label"].values).all(1)
    study.save_arrays(
        "cohort_permutation",
        patients=np.array(patients),
        real=real,
        bal_acc=scores[..., 0].astype(np.float32),
        auc=scores[..., 1].astype(np.float32),
    )


def _relabel_job(study, sub, labelings):
    rec = study.recording(sub)
    X, _, groups = rec.means(study.config.win, study.config.step)
    folds = signals.block_folds(rec.blocks)
    out = []
    for labels in labelings:
        y = labels[groups]
        s = models.scores(y, models.cross_validate(X, y, groups, folds)[0])
        out.append((s["bal_acc"], s["auc"]))
    return out
