"""Statistics over patients, and results/summary.md, both from the saved tables."""

from __future__ import annotations

import pandas as pd
from scipy import stats

from . import anatomy, models
from .study import Study

MIN_ELECTRODES = 3  # a patient counts for an area with at least this many electrodes there
DECODERS = {"logreg": "Logistic regression", "cnn": "CNN", "lstm": "LSTM"}


# ------------------------------------------------------------------ statistics


def permutation_table(study: Study) -> pd.DataFrame:
    """Exact block-relabeling p-value per patient, corrected over patients."""
    a = study.arrays("cohort_permutation")
    real = a["real"]
    p = (a["bal_acc"] >= a["bal_acc"][:, real]).mean(1)
    return pd.DataFrame({"patient": a["patients"], "p": p, "sig": models.fdr(p)})


def group_permutation(study: Study) -> dict:
    """The same test for the average score of all patients, who saw the same film."""
    a = study.arrays("cohort_permutation")
    mean = a["bal_acc"].mean(0)
    observed = mean[a["real"]].item()
    return {
        "observed": observed,
        "best_other": mean[~a["real"]].max(),
        "p": (mean >= observed).mean(),
        "n": len(mean),
    }


def area_table(study: Study, column: str, null: float):
    """One value per patient and area, tested over patients against `null`.

    Electrodes of one patient are not independent, so they are averaged first. The test is a
    Wilcoxon signed-rank test, corrected over areas. Returns the table and the patient values.
    """
    e = study.table("electrodes").merge(study.table("cohort_electrodes"), on=["patient", "channel"])
    rows, values = [], {}
    for area in anatomy.AREAS:
        groups = e[e["area"] == area].groupby("patient")[column]
        v = groups.mean()[groups.size() >= MIN_ELECTRODES].values
        if len(v) == 0:
            continue
        values[area] = v
        p = stats.wilcoxon(v - null).pvalue if len(v) > 1 else 1.0
        rows.append({"area": area, "patients": len(v), "mean": v.mean(), "p": p})
    table = pd.DataFrame(rows)
    table["sig"] = models.fdr(table["p"])
    return table, values


def coverage_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Average output of each decoder by how much of the window is filled by words."""
    t = predictions
    speech = t[t["label"] == 1]
    names = ["pause", "up to 1/3", "1/3 to 2/3", "over 2/3"]
    bins = pd.cut(speech["word_cover"], [-0.01, 0, 1 / 3, 2 / 3, 1], labels=names)
    decoders = [d for d in DECODERS if d in t]
    table = speech.groupby(bins, observed=False)[decoders].mean()
    table.index = table.index.astype(str)
    table.loc["music"] = t.loc[t["label"] == 0, decoders].mean()
    return table.reset_index(names="words")


def coverage_against_score(study: Study) -> dict:
    """Does a patient with more electrodes near auditory cortex decode better?"""
    e = study.table("electrodes")
    near = e[e["area"].isin(["STG", "supramarginal", "Heschl's gyrus"])].groupby("patient").size()
    t = study.table("cohort_decoders").query("decoder == 'logreg' and split == 'block'")
    t = t[t["patient"].isin(e["patient"].unique())].set_index("patient")
    n = near.reindex(t.index).fillna(0)
    near_test, all_test = stats.spearmanr(n, t["auc"]), stats.spearmanr(t["n_channels"], t["auc"])
    return {
        "rho_near": near_test.statistic,
        "p_near": near_test.pvalue,
        "rho_all": all_test.statistic,
        "p_all": all_test.pvalue,
        "patients": len(t),
    }


# ------------------------------------------------------------------ text


def _pct(x, digits=1):
    return f"{100 * x:.{digits}f} %"


def _p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.2f}"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def cohort_scores(study):
    t = study.table("cohort_decoders")
    n = t["patient"].nunique()
    rows, reference = [], None
    for decoder, split in (
        ("logreg", "block"),
        ("cnn", "block"),
        ("lstm", "block"),
        ("logreg", "random"),
    ):
        d = t[(t["decoder"] == decoder) & (t["split"] == split)].sort_values("patient")
        v = d["bal_acc"].values
        reference = v if reference is None else reference
        name = DECODERS[decoder] + (", random windows" if split == "random" else "")
        versus = "" if v is reference else _p(stats.wilcoxon(v, reference).pvalue)
        rows.append(
            (
                name,
                f"{100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f} %",
                f"{100 * v.min():.0f} to {100 * v.max():.0f} %",
                f"{d['auc'].mean():.3f}",
                "" if split == "random" else f"{d['blocks_correct'].mean():.1f}",
                versus,
            )
        )
    header = (
        "Decoder",
        "Balanced accuracy",
        "Range",
        "AUC",
        "Blocks correct of 13",
        "p against the first row",
    )
    text = _table(header, rows)
    if study.has("cohort_permutation"):
        p, g = permutation_table(study), group_permutation(study)
        text += (
            f"\n\nThe logistic regression beats chance in {p['sig'].sum()} of {n} patients (exact "
            f"block relabeling, false discovery rate 5 %). Averaged over patients the true labels "
            f"score {_pct(g['observed'])} and the best of the other {g['n'] - 1:,} relabelings "
            f"{_pct(g['best_other'])} (p = {g['p']:.4f})."
        )
    return text


def patients(study):
    t = study.table("cohort_decoders")
    wide = t.assign(key=t["decoder"] + "_" + t["split"]).pivot(
        index="patient", columns="key", values="bal_acc"
    )
    first = t[(t["decoder"] == "logreg") & (t["split"] == "block")].set_index("patient")
    p = permutation_table(study).set_index("patient")
    pause = study.table("cohort_pauses").set_index("patient")
    rows = [
        (
            f"sub-{s}",
            int(first.loc[s, "n_channels"]),
            _pct(first.loc[s, "bal_acc"]),
            f"{first.loc[s, 'auc']:.3f}",
            int(first.loc[s, "blocks_correct"]),
            _p(p.loc[s, "p"]),
            _pct(wide.loc[s, "cnn_block"]),
            _pct(wide.loc[s, "lstm_block"]),
            _pct(wide.loc[s, "logreg_random"]),
            f"{pause.loc[s, 'auc']:.3f}",
            _p(pause.loc[s, "p"]),
        )
        for s in first.sort_values("auc", ascending=False).index
    ]
    header = (
        "Patient",
        "Electrodes",
        "Linear",
        "AUC",
        "Blocks correct",
        "p",
        "CNN",
        "LSTM",
        "Linear, random split",
        "Speech against pause, AUC",
        "p",
    )
    return _table(header, rows)


def cohort_pauses(study):
    t = study.table("cohort_pauses")
    test = stats.wilcoxon(t["auc"] - t["null_mean"])
    return (
        f"A decoder trained inside speech blocks only separates speech from pauses with an average "
        f"AUC of {t['auc'].mean():.3f} (median {t['auc'].median():.3f}), against "
        f"{t['null_mean'].mean():.3f} with shifted labels (p {_p(test.pvalue)}). It is significant "
        f"in {int(t['sig'].sum())} of {len(t)} patients (false discovery rate 5 %)."
    )


def areas(study):
    auc, _ = area_table(study, "auc", 0.5)
    preference, _ = area_table(study, "t_speech", 0.0)
    timing, _ = area_table(study, "r_timing", 0.0)

    def star(row, digits, sign=""):
        return f"{row['mean']:{sign}.{digits}f}" + ("*" if row["sig"] else "")

    rows = [
        (a["area"], a["patients"], star(a, 3), star(b, 2, "+"), star(c, 3))
        for (_, a), (_, b), (_, c) in zip(
            auc.iterrows(), preference.iterrows(), timing.iterrows(), strict=True
        )
    ]
    text = _table(
        (
            "Area",
            "Patients",
            "AUC of one electrode",
            "Speech against music (t)",
            "Timing model (r)",
        ),
        rows,
    )
    c = coverage_against_score(study)
    return (
        f"{text}\n\nEach patient with at least {MIN_ELECTRODES} electrodes in an area counts once. "
        f"A star marks p < 0.05 over patients after correction over areas.\n\nA patient's AUC goes "
        f"with the number of electrodes on the STG and supramarginal gyrus (Spearman "
        f"{c['rho_near']:.2f}, p {_p(c['p_near'])}) and with the number of all electrodes "
        f"({c['rho_all']:.2f}, p {_p(c['p_all'])}), {c['patients']} patients."
    )


def case_decoders(study):
    t = study.table("case_decoders")
    rows = []
    for decoder, d in t.groupby("decoder", sort=False):
        many = len(d) > 1
        acc, auc = d["bal_acc"], d["auc"]
        rows.append(
            (
                DECODERS[decoder],
                f"{100 * acc.mean():.1f}" + (f" ± {100 * acc.std():.1f} %" if many else " %"),
                f"{auc.mean():.3f}" + (f" ± {auc.std():.3f}" if many else ""),
                f"{d['blocks_correct'].mean():.0f}",
            )
        )
    text = _table(("Decoder", "Balanced accuracy", "AUC", "Blocks correct of 13"), rows)
    if study.has("case_permutation"):
        p = study.table("case_permutation")
        real = p.loc[p["real"], "bal_acc"].item()
        share = (p["bal_acc"] >= real).mean()
        text += f"\n\nExact block relabeling, p = {share:.4f} ({len(p):,} relabelings)."
    return text


def case_sweeps(study):
    parts = []
    t = study.table("case_splits").pivot(index="decoder", columns="split", values="bal_acc")
    rows = [
        (DECODERS[d], _pct(r["block"]), _pct(r["random"]))
        for d, r in t.sort_index(ascending=False).iterrows()
    ]
    parts.append(_table(("Test set", "Whole blocks", "Random windows"), rows))
    t = study.table("case_windows").pivot(index="win", columns="decoder", values="bal_acc")
    rows = [(f"{w:g} s", _pct(r["logreg"]), _pct(r["cnn"])) for w, r in t.iterrows()]
    parts.append(_table(("Window", "Logistic regression", "CNN"), rows))
    t = study.table("case_bands")
    parts.append(
        _table(
            ("Bands", "Balanced accuracy"),
            [
                (b.replace("hfb", "high frequencies"), _pct(v))
                for b, v in zip(t["bands"], t["bal_acc"], strict=True)
            ],
        )
    )
    t = study.table("case_regions")
    whole = t[t["draw"] < 0]
    eight = t[t["draw"] >= 0].groupby("region")["bal_acc"].median()
    rows = [
        (
            r["region"],
            r["n_channels"],
            _pct(r["bal_acc"]),
            _pct(eight[r["region"]]) if r["region"] in eight else "",
        )
        for _, r in whole.iterrows()
    ]
    parts.append(
        _table(("Region", "Electrodes", "Balanced accuracy", "Median of random sets of 8"), rows)
    )
    t = study.table("case_occlusion")
    rows = [(r["region"], f"{r['cnn_auc_drop']:+.3f}") for _, r in t.iterrows()]
    parts.append(_table(("Region hidden from the trained CNN", "Drop in AUC"), rows))
    best = study.table("case_electrodes").sort_values("auc", ascending=False).iloc[0]
    parts.append(
        f"The best single electrode is {best['channel']} with an AUC of {best['auc']:.3f}."
    )
    return "\n\n".join(parts)


def case_pauses(study):
    t = coverage_table(study.table("case_predictions"))
    decoders = [d for d in DECODERS if d in t]
    rows = [(r["words"], *(f"{r[d]:.2f}" for d in decoders)) for _, r in t.iterrows()]
    text = _table(("Words in the window", *(DECODERS[d] for d in decoders)), rows)
    t = study.table("case_pauses")
    rows = [
        (r["channels"], f"{r['auc']:.3f}", f"{r['null_95']:.3f}", f"{r['p']:.3f}")
        for _, r in t.iterrows()
    ]
    header = ("Speech against pauses", "AUC", "95 % of shifted labels", "p")
    return text + "\n\n" + _table(header, rows)


def case_mapping(study):
    m = study.table("electrodes").merge(study.table("case_mapping"), on="channel")
    m = m[m["patient"] == study.config.case]
    rows = []
    for area in anatomy.AREAS:
        d = m[m["area"] == area]
        if len(d):
            counts = (int(d[c].sum()) for c in ("sig_sound", "sig_speech", "sig_timing"))
            rows.append((area, len(d), *counts))
    header = (
        "Area",
        "Electrodes",
        "Music above rest",
        "Speech above music",
        "Follow speech timing",
    )
    gain = m[m["sig_phonetic"]].sort_values("gain_phonetic", ascending=False)
    named = ", ".join(
        f"{c} ({g:+.3f})" for c, g in zip(gain["channel"], gain["gain_phonetic"], strict=True)
    )
    return (
        f"{_table(header, rows)}\n\n"
        f"Phonetic features add to the timing model in {len(gain)} of the "
        f"{int(m['sig_timing'].sum())} electrodes that follow speech timing"
        + (f": {named}." if len(gain) else ".")
        + f" Over all electrodes {int(m['sig_phonetic_all'].sum())} pass the correction."
    )


SECTIONS = (
    ("All patients", cohort_scores, ("cohort_decoders",)),
    ("Speech against pauses in all patients", cohort_pauses, ("cohort_pauses",)),
    ("Areas of the brain", areas, ("electrodes", "cohort_electrodes", "cohort_decoders")),
    ("Case study, sub-20", case_decoders, ("case_decoders",)),
    (
        "Case study, what matters",
        case_sweeps,
        (
            "case_splits",
            "case_windows",
            "case_bands",
            "case_regions",
            "case_occlusion",
            "case_electrodes",
        ),
    ),
    ("Case study, speech and pauses", case_pauses, ("case_predictions", "case_pauses")),
    ("Case study, sound and speech", case_mapping, ("case_mapping", "electrodes")),
    ("Every patient", patients, ("cohort_decoders", "cohort_permutation", "cohort_pauses")),
)


def write(study: Study):
    parts = ["# Results", "Generated from the saved tables by `ieegspeech figures`."]
    for title, section, needs in SECTIONS:
        if all(study.has(name) for name in needs):
            parts += [f"## {title}", section(study)]
    path = study.results / "summary.md"
    path.write_text("\n\n".join(parts) + "\n")
    return path
