"""Settings of the study and the files it reads and writes."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import dataset, models, signals


@dataclass(frozen=True)
class Config:
    """Every number that defines the experiments. The defaults are the reported study."""

    case: str = dataset.CASE  # the patient of the case study
    patients: tuple = field(default_factory=lambda: tuple(dataset.cohort()))
    win: float = 1.0  # window length in seconds
    step: float = 0.25
    seeds: tuple = (0, 1, 2, 3, 4)  # network seeds in the case study. The cohort uses the first.
    win_lengths: tuple = (0.25, 0.5, 1.0, 2.0, 4.0)
    n_draws: int = 100  # random sets of channels per region
    # Speech against pauses, inside speech blocks
    lag: float = 0.1  # delay of the brain response in seconds
    pause_win: float = 0.5
    pause_step: float = 0.125
    min_cover: float = 0.8  # share of a window that words must fill to count as speech
    n_rotations: int = 200
    # Encoding models
    lowpass: float = 8.0  # Hz
    n_lags: int = 26  # 0 to 400 ms at 64 Hz
    n_shuffles: int = 1000
    # Block relabelings. None runs all 1716 of them.
    n_relabelings: int | None = None

    @classmethod
    def smoke(cls, **changes):
        """Few repeats, for the tests."""
        small = dict(
            seeds=(0,),
            win_lengths=(0.5, 1.0),
            n_draws=2,
            n_rotations=5,
            n_lags=4,
            n_shuffles=3,
            n_relabelings=6,
        )
        return cls(**{**small, **changes})


# Grid names of the case-study patient, grouped by the part of the brain they cover. The strips sT
# and vT lie under the temporal lobe.
CASE_REGIONS = {
    "temporal": ("T", "sT", "vT"),
    "parietal": ("P", "PO"),
    "frontal": ("F",),
    "occipital": ("Oc",),
}


@dataclass
class Recording:
    """The band envelopes of one patient during the film, with block and channel information."""

    env: np.ndarray  # (bands, channels, times)
    times: np.ndarray
    channels: np.ndarray
    blocks: pd.DataFrame

    def windows(self, win, step, blocks=None):
        return signals.make_windows(
            self.times, self.blocks if blocks is None else blocks, win, step
        )

    def means(self, win, step):
        """Window means, labels and block numbers, which is all the logistic regression needs."""
        w, n = self.windows(win, step)
        X = signals.window_means(self.env, w["start"].values, n)
        return X, w["label"].values, w["block"].values


class Study:
    """The settings and the folders of one run of the study.

    Tables go to <results>/tables, arrays for the figures to <results>/arrays and figures to
    <results>/figures. Envelopes are large, so they go to a separate cache folder.
    """

    def __init__(self, config=None, results="results", cache="cache", data="data", workers=None):
        self.config = config or Config()
        self.results, self.cache = Path(results), Path(cache)
        self.root = Path(data) / dataset.DATASET
        self.fs_root = Path(data) / "fs"
        self.workers = workers or max(1, min(14, (os.cpu_count() or 2) - 2))
        for sub in ("tables", "arrays", "figures"):
            (self.results / sub).mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ inputs

    def recording(self, sub: str) -> Recording:
        """Envelopes of one patient, computed once and then read from the cache."""
        path = self.cache / f"sub-{sub}.npz"
        if not path.exists():
            raw, _ = dataset.load_raw(sub, self.root)
            clean = signals.preprocess(raw)
            env, times = signals.band_envelopes(clean)
            part = path.with_suffix(".part.npz")
            np.savez(part, env=env, times=times, channels=np.array(clean.ch_names))
            part.replace(path)
        with np.load(path) as f:
            blocks = dataset.load_blocks(sub, self.root)
            return Recording(f["env"], f["times"], f["channels"], blocks)

    def annotation(self, blocks, level="words"):
        return dataset.load_annotation(blocks, self.root, level)

    # ------------------------------------------------------------------ outputs

    def save_table(self, name, rows) -> pd.DataFrame:
        table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        table.to_csv(self.results / "tables" / f"{name}.csv", index=False, float_format="%.6g")
        return table

    def table(self, name) -> pd.DataFrame:
        return pd.read_csv(self.results / "tables" / f"{name}.csv", dtype={"patient": str})

    def save_arrays(self, name, **arrays):
        np.savez_compressed(self.results / "arrays" / f"{name}.npz", **arrays)

    def arrays(self, name) -> dict:
        with np.load(self.results / "arrays" / f"{name}.npz") as f:
            return dict(f)

    def has(self, name) -> bool:
        """Whether a table or an array file of this name has been saved."""
        files = (self.results / "tables" / f"{name}.csv", self.results / "arrays" / f"{name}.npz")
        return any(f.exists() for f in files)

    # ------------------------------------------------------------------ work

    def map(self, function, jobs):
        """Run `function(*job)` for every job in worker processes with one thread each."""
        pool = Parallel(n_jobs=self.workers, max_nbytes="1M")
        return pool(delayed(_single_thread)(function, job) for job in jobs)

    def cross_validate(self, jobs):
        """`models.cross_validate(*job)` for every job, with the folds spread over the workers.

        Each fold sets its own random seed, so the result does not depend on the number of workers.
        """
        folds = [(X, y, g, fold, *rest) for X, y, g, all_folds, *rest in jobs for fold in all_folds]
        fitted = iter(self.map(models.fit_fold, folds))
        return [
            models.join_folds(y, g, all_folds, [next(fitted) for _ in all_folds])
            for _, y, g, all_folds, *_ in jobs
        ]


def _single_thread(function, job):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(1):
        return function(*job)
