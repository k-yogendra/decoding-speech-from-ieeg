"""Draw every figure from the saved tables and arrays. No model is trained here."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

from . import anatomy, dataset
from .study import Study

SPEECH, MUSIC, AQUA, VIOLET = "#eb6834", "#2a78d6", "#1baf7a", "#6a4ce2"
INK, SOFT, LINE = "#191919", "#666666", "#b9b9b9"
DECODER = {
    "logreg": ("Logistic regression", INK),
    "cnn": ("CNN", AQUA),
    "lstm": ("LSTM", VIOLET),
}
BANDS = {
    "delta": "delta\n1-4",
    "theta": "theta\n5-8",
    "alpha": "alpha\n8-12",
    "beta": "beta\n13-24",
    "hfb": "high\n60-120",
    "all but hfb": "all but\nhigh",
    "all": "all five",
}
DIVERGING = LinearSegmentedColormap.from_list("diverging", [MUSIC, "#f1f1f1", SPEECH])
BLUES = LinearSegmentedColormap.from_list("blues", ["#e4effb", "#84b9f3", "#2a78d6", "#0e3d7e"])
STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 170,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": LINE,
    "axes.labelcolor": INK,
    "xtick.color": SOFT,
    "ytick.color": SOFT,
    "text.color": INK,
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "legend.frameon": False,
}


def _save(study: Study, fig, name):
    fig.savefig(study.results / "figures" / f"{name}.png")
    plt.close(fig)


def _percent_axis(ax, lo, hi, label="Balanced accuracy (%)", axis="y"):
    ticks = np.arange(lo, hi + 1e-9, 0.1)
    getattr(ax, f"set_{axis}lim")(lo, hi)
    getattr(ax, f"set_{axis}ticks")(ticks, [f"{100 * t:.0f}" for t in ticks])
    getattr(ax, f"set_{axis}label")(label)


def _block_strip(ax, onsets, length, word_onsets):
    """The blocks of the film as a coloured strip with a tick at every word."""
    for k, on in enumerate(onsets):
        ax.axvspan(on, on + length, color=SPEECH if k % 2 else MUSIC, lw=0)
        label = "speech" if k % 2 else "music"
        ax.text(on + length / 2, 0.7, label, ha="center", va="center", color="white", fontsize=8)
    ax.vlines(word_onsets, 0.05, 0.38, color="white", lw=0.5)
    ax.set_ylim(0, 1)
    ax.set_axis_off()


# ------------------------------------------------------------------ brains


TONE = {"base": 0.52, "light": 0.42, "fold": 0.08, "tint": (1.0, 1.0, 1.0)}


def draw_brain(ax, fs_dir, side="lh", tone=TONE):
    """Shaded side view of the template's outer surface."""
    vertices, triangles, sulc = anatomy.pial_surface(fs_dir, side)
    corners = vertices[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    toward = -1 if side == "lh" else 1  # the viewer looks along the x axis
    facing = normal[:, 0] * toward > 0
    corners, normal = corners[facing], normal[facing]
    depth = np.argsort(corners[:, :, 0].mean(1) * toward)
    light = np.array([toward * 0.8, 0.15, 0.6])
    shade = np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    fold = sulc[triangles[facing]].mean(1) > 0
    grey = np.clip(tone["base"] + tone["light"] * shade - tone["fold"] * fold, 0, 1)[depth]
    faces = PolyCollection(
        corners[depth][:, :, 1:],
        facecolors=np.clip(grey[:, None] * np.array(tone["tint"]), 0, 1),
        edgecolors="face",
        linewidths=0.2,
        rasterized=True,
    )
    ax.add_collection(faces)
    ax.autoscale_view()
    ax.set_aspect("equal")
    if side == "lh":
        ax.invert_xaxis()  # the front of the brain is on the left
    ax.set_axis_off()


def _on_brain(ax, snapped, values, side="lh", s=30, edges=None, **colour):
    """Electrodes on a side view. Faded markers lie on the inner or lower surface."""
    x = snapped[:, 0] * (-1 if side == "lh" else 1)
    drawn = None
    for outer in (False, True):
        m = (x > 0) & ((x > 35) == outer)
        if m.any():
            drawn = ax.scatter(
                snapped[m, 1],
                snapped[m, 2],
                c=values[m],
                s=s,
                alpha=1.0 if outer else 0.35,
                edgecolors="white" if edges is None else np.asarray(edges)[m],
                linewidths=0.4 if edges is None else 0.9,
                zorder=3,
                **colour,
            )
    return drawn


# ------------------------------------------------------------------ all patients


def film(study: Study):
    """Decoder output of every patient over the film."""
    a = study.arrays("cohort_traces")
    t = study.table("cohort_decoders").query("decoder == 'logreg' and split == 'block'")
    order = np.argsort(-t.set_index("patient")["auc"].loc[a["patients"]].values)
    onsets = 30.0 * np.arange(13)
    words = dataset.load_annotation(dataset.load_blocks(root=study.root), study.root)
    words = words["onset"] - dataset.load_blocks(root=study.root)["onset"].iloc[0]
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 6.6),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [0.45, 4, 1.5]},
    )
    _block_strip(axes[0], onsets, 30, words)
    step = a["time"][1] - a["time"][0]
    extent = [a["time"][0] - step / 2, a["time"][-1] + step / 2, len(order), 0]
    image = axes[1].imshow(
        a["p"][order], aspect="auto", cmap=DIVERGING, vmin=0, vmax=1, extent=extent
    )
    axes[1].set_ylabel(f"{len(order)} patients, best on top")
    axes[1].set_yticks([])
    bar = fig.colorbar(image, ax=axes[1], pad=0.01, ticks=[0, 0.5, 1])
    bar.set_label("Decoded probability of speech")
    bar.outline.set_visible(False)
    mean = a["p"].mean(0)
    for k, on in enumerate(onsets):
        axes[2].axvspan(on, on + 30, color=SPEECH if k % 2 else MUSIC, alpha=0.13, lw=0)
    axes[2].plot(a["time"], mean, color=INK, lw=1.4)
    axes[2].axhline(0.5, color=SOFT, lw=0.7, ls=":")
    axes[2].set(ylim=(0, 1), yticks=[0, 0.5, 1], ylabel="Average", xlim=(0, 390))
    axes[2].set_xlabel("Time in the film (s)")
    _save(study, fig, "film")


def cohort_scores(study: Study):
    """Scores of every patient, and the networks against the linear model."""
    t = study.table("cohort_decoders")
    wide = t.assign(key=t["decoder"] + " " + t["split"]).pivot(
        index="patient", columns="key", values="bal_acc"
    )
    wide = wide.sort_values("logreg block")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11, 4.2), layout="constrained", gridspec_kw={"width_ratios": [2.3, 1]}
    )
    x = np.arange(len(wide))
    ax.vlines(x, wide["logreg block"], wide["logreg random"], color="#e3e3e3", lw=1.5, zorder=1)
    ax.plot(
        x,
        wide["logreg random"],
        "o",
        ms=5,
        mfc="white",
        mec=SOFT,
        clip_on=False,
        label="tested on random windows",
    )
    ax.plot(x, wide["logreg block"], "o", ms=6, color=MUSIC, label="tested on unseen blocks")
    ax.axhline(0.5, color=SOFT, lw=0.8, ls=":")
    ax.text(len(x) - 1, 0.507, "chance", ha="right", va="bottom", color=SOFT, fontsize=9)
    _percent_axis(ax, 0.4, 1.0)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(x)} patients, sorted by score")
    ax.set_title("Logistic regression in every patient", pad=10)
    ax.legend(loc="lower right", ncols=2)
    lo = np.floor(10 * wide[[f"{d} block" for d in DECODER]].min().min()) / 10
    bx.plot([lo, 1], [lo, 1], color=LINE, lw=0.9)
    for name in ("cnn", "lstm"):
        label, colour = DECODER[name]
        marker = "o" if name == "cnn" else "^"
        bx.plot(
            wide["logreg block"],
            wide[f"{name} block"],
            marker,
            color=colour,
            ms=6,
            mec="white",
            mew=0.5,
            label=label,
        )
    _percent_axis(bx, lo, 1.0, "Logistic regression (%)", "x")
    _percent_axis(bx, lo, 1.0, "Network (%)")
    bx.set_aspect("equal")
    bx.set_title("Networks against the linear model")
    bx.legend(loc="upper left")
    _save(study, fig, "cohort_scores")


def brain_map(study: Study):
    """Every electrode of every patient on the template brain, and a summary by area."""
    from .summary import area_table

    e = study.table("electrodes").merge(study.table("cohort_electrodes"), on=["patient", "channel"])
    fs_dir = anatomy.fsaverage(study.fs_root)
    snapped = anatomy.snap_to_surface(e[["x", "y", "z"]].values, fs_dir)
    order = np.argsort(e["auc"].values)  # the best electrodes are drawn last
    fig = plt.figure(figsize=(11, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])
    for k, (side, name) in enumerate((("lh", "Left"), ("rh", "Right"))):
        ax = fig.add_subplot(grid[0, k])
        draw_brain(ax, fs_dir, side)
        dots = _on_brain(
            ax, snapped[order], e["auc"].values[order], side, s=17, cmap=BLUES, vmin=0.5, vmax=0.95
        )
        n = (snapped[:, 0] < 0).sum() if side == "lh" else (snapped[:, 0] >= 0).sum()
        ax.set_title(f"{name} hemisphere, {n:,} electrodes")
    bar = fig.colorbar(dots, ax=fig.axes[:2], shrink=0.7, pad=0.01, extend="both")
    bar.set_label("AUC of one electrode alone")
    bar.outline.set_visible(False)
    panels = (
        ("auc", 0.5, "AUC of single electrodes"),
        ("r_timing", 0.0, "Fit of the speech timing model (r)"),
    )
    for k, (column, null, label) in enumerate(panels):
        ax = fig.add_subplot(grid[1, k])
        table, values = area_table(study, column, null)
        for row, area in enumerate(table["area"][::-1]):
            v = values[area]
            jitter = np.random.default_rng(0).uniform(-0.16, 0.16, len(v))
            ax.plot(v, row + jitter, "o", color="#9dc8f7", ms=4, mec="white", mew=0.3)
            ax.plot(np.mean(v), row, "D", color="#0e3d7e", ms=6, mec="white", mew=0.6)
        ax.axvline(null, color=SOFT, lw=0.8, ls=":")
        names = [f"{a} ({len(values[a])})" for a in table["area"][::-1]]
        ax.set_yticks(range(len(names)), names if k == 0 else [])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_xlabel(label)
        ax.set_title(
            "Average of each patient (light) and of all (dark)" if k == 0 else "Inside speech"
        )
    _save(study, fig, "brain_map")


def pauses(study: Study):
    """Do the decoders follow the speech itself?"""
    case = study.table("case_predictions")
    t = study.table("cohort_pauses").sort_values("auc")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1, 1.7]}
    )
    from .summary import coverage_table

    table = coverage_table(case)
    x = np.arange(len(table))
    for name, (label, colour) in DECODER.items():
        ax.plot(x[:-1], table[name][:-1], "o-", color=colour, lw=1.8, ms=6, label=label)
        ax.plot(x[-1], table[name].iloc[-1], "o", color=colour, ms=6)
    ax.set_xticks(x, ["pause", "up to\n1/3", "1/3 to\n2/3", "over\n2/3", "music"])
    ax.set(ylim=(0, 1), ylabel="Average probability of speech")
    ax.set_xlabel("Share of the window filled by words")
    ax.set_title("Case study, main decoders")
    ax.legend(loc="upper left", fontsize=9)
    y = np.arange(len(t))
    sig = t["sig"].values.astype(bool)
    bx.vlines(y, t["null_mean"], t["null_95"], color="#dcdcdc", lw=4, label="shifted labels")
    bx.plot(y[sig], t["auc"][sig], "o", color=MUSIC, ms=6, label="significant")
    bx.plot(y[~sig], t["auc"][~sig], "o", mfc="white", mec=MUSIC, ms=6, label="not significant")
    bx.axhline(0.5, color=SOFT, lw=0.8, ls=":")
    bx.set_xticks([])
    bx.set_xlabel(f"{len(t)} patients, sorted by score")
    bx.set_ylabel("AUC, speech against pauses")
    bx.set_title("All patients, decoder trained inside speech blocks only")
    bx.legend(loc="upper left", fontsize=9)
    _save(study, fig, "pauses")


def permutation(study: Study):
    a = study.arrays("cohort_permutation")
    mean = a["bal_acc"].mean(0)
    fig, ax = plt.subplots(figsize=(6.4, 3), layout="constrained")
    ax.hist(mean[~a["real"]], bins=40, color="#c9c9c9")
    ax.axvline(mean[a["real"]].item(), color=SPEECH, lw=2)
    ax.annotate(
        "true labels",
        (mean[a["real"]].item(), ax.get_ylim()[1] * 0.85),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
    )
    ax.set_xlabel("Balanced accuracy, average of all patients (%)")
    ticks = ax.get_xticks()
    ax.set_xticks(ticks, [f"{100 * v:.0f}" for v in ticks])
    ax.set_ylabel("Relabelings")
    ax.set_title(f"All {len(mean):,} ways to call 6 of the 13 blocks speech")
    _save(study, fig, "permutation")


# ------------------------------------------------------------------ case study


def case_film(study: Study):
    t = study.table("case_predictions")
    blocks = dataset.load_blocks(study.config.case, study.root)
    words = study.annotation(blocks)
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(11, 5.6),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [0.45, 1, 1, 1]},
    )
    _block_strip(axes[0], blocks["onset"], 30, words["onset"])
    for ax, (name, (label, _)) in zip(axes[1:], DECODER.items(), strict=True):
        for i, b in blocks.iterrows():
            ax.axvspan(
                b["onset"], b["offset"], color=SPEECH if b["label"] else MUSIC, alpha=0.13, lw=0
            )
            m = t["block"] == i
            ax.plot(t["t0"][m] + study.config.win / 2, t[name][m], color=INK, lw=1)
        ax.axhline(0.5, color=SOFT, lw=0.7, ls=":")
        ax.set(ylim=(-0.02, 1.02), yticks=[0, 0.5, 1])
        ax.set_title(label)
    axes[2].set_ylabel("Decoded probability of speech")
    axes[-1].set_xlabel("Time in the recording (s)")
    axes[-1].set_xlim(blocks["onset"].iloc[0], blocks["offset"].iloc[-1])
    _save(study, fig, "case_film")


def case_sweeps(study: Study):
    """Window length, frequency bands and regions."""
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(11.5, 3.5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.45, 1]}
    )
    t = study.table("case_windows")
    for name in ("logreg", "cnn"):
        label, colour = DECODER[name]
        d = t[t["decoder"] == name]
        ax.plot(d["win"], d["bal_acc"], "o-", color=colour, lw=1.8, ms=6, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(t["win"].unique()), [f"{w:g}" for w in sorted(t["win"].unique())])
    ax.set_xlabel("Window length (s)")
    _percent_axis(ax, 0.7, 1.0)
    ax.set_title("Longer windows")
    ax.legend(loc="lower right", fontsize=9)
    t = study.table("case_bands")
    colours = [MUSIC] * 5 + ["#9dc8f7", "#0e3d7e"]
    bars = bx.bar([BANDS[b] for b in t["bands"]], t["bal_acc"], color=colours, width=0.66)
    bx.bar_label(bars, [f"{100 * v:.0f}" for v in t["bal_acc"]], padding=2, fontsize=9)
    bx.tick_params(axis="x", labelsize=8, length=0, labelcolor=INK)
    _percent_axis(bx, 0.5, 1.0, "")
    bx.set_title("One frequency band at a time (Hz)")
    t = study.table("case_regions")
    names = ["temporal", "occipital", "parietal", "frontal"]
    whole = t[t["draw"] < 0].set_index("region")
    bars = cx.bar(names, whole.loc[names, "bal_acc"], color=MUSIC, width=0.6)
    for i, name in enumerate(names):
        v = t.loc[(t["region"] == name) & (t["draw"] >= 0), "bal_acc"]
        if len(v):
            jitter = np.random.default_rng(1).uniform(-0.06, 0.06, len(v))
            cx.plot(i + 0.4 + jitter, v, "o", ms=2.2, color=SOFT, alpha=0.5)
    cx.bar_label(
        bars, [f"{100 * v:.0f}" for v in whole.loc[names, "bal_acc"]], padding=2, fontsize=9
    )
    cx.tick_params(axis="x", length=0, labelcolor=INK)
    _percent_axis(cx, 0.5, 1.0, "")
    cx.set_title("One region at a time")
    _save(study, fig, "case_sweeps")


def case_training(study: Study):
    t = study.table("case_training")
    t = t[t["seed"] == t["seed"].min()]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("cnn", "lstm"), strict=True):
        for k, (_, d) in enumerate(t[t["decoder"] == name].groupby("fold")):
            label = ("training", "validation") if k == 0 else (None, None)
            ax.plot(d["epoch"], d["train_loss"], color=LINE, lw=1.2, label=label[0])
            ax.plot(d["epoch"], d["val_loss"], color=DECODER[name][1], lw=1.4, label=label[1])
        ax.set_title(DECODER[name][0])
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Loss")
    _save(study, fig, "case_training")


def mapping(study: Study):
    """Sound, speech, timing and phonetic maps of the case-study patient."""
    m = study.table("case_mapping")
    e = study.table("electrodes").query("patient == @study.config.case")
    m = e.merge(m, on="channel")
    fs_dir = anatomy.fsaverage(study.fs_root)
    snapped = anatomy.snap_to_surface(m[["x", "y", "z"]].values, fs_dir)
    panels = (
        ("t_sound", "sig_sound", "Music against rest (t)", True),
        ("t_speech", "sig_speech", "Speech against music (t)", True),
        ("r_timing", "sig_timing", "Fit of the speech timing model (r)", False),
        ("gain_phonetic", "sig_phonetic", "Gain from the kind of speech sound (r)", True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (column, sig, title, both_ways) in zip(axes.ravel(), panels, strict=True):
        v = m[column].values
        top = np.abs(v).max()
        colour = {"cmap": DIVERGING if both_ways else BLUES, "vmin": -top if both_ways else 0}
        draw_brain(ax, fs_dir)
        edges = np.where(m[sig], INK, "white")
        dots = _on_brain(ax, snapped, v, s=42, edges=edges, vmax=top, **colour)
        ax.set_title(title)
        bar = fig.colorbar(dots, ax=ax, shrink=0.65, pad=0.01)
        bar.outline.set_visible(False)
    _save(study, fig, "mapping")


FIGURES = {
    film: ("cohort_traces", "cohort_decoders"),
    cohort_scores: ("cohort_decoders",),
    brain_map: ("electrodes", "cohort_electrodes"),
    pauses: ("case_predictions", "cohort_pauses"),
    permutation: ("cohort_permutation",),
    case_film: ("case_predictions",),
    case_sweeps: ("case_windows", "case_bands", "case_regions"),
    case_training: ("case_training",),
    mapping: ("case_mapping", "electrodes"),
}


def draw_all(study: Study) -> list[str]:
    """Draw every figure whose tables exist."""
    drawn = []
    with plt.rc_context(STYLE):
        for draw, needs in FIGURES.items():
            if all(study.has(name) for name in needs):
                draw(study)
                drawn.append(draw.__name__)
    return drawn
