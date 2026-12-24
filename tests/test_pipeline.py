"""The whole study on made-up recordings of two patients."""

import numpy as np
import pandas as pd
import pytest

from ieegspeech import anatomy, models, plots, signals, summary
from ieegspeech.experiments import anatomy as anatomy_stage
from ieegspeech.experiments import case, cohort, mapping
from ieegspeech.study import Config, Study

from .conftest import BLOCK


@pytest.fixture(scope="module")
def study(data_folder, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    config = Config.smoke(patients=("02", "20"))
    study = Study(config, out / "results", out / "cache", data_folder, workers=1)
    with pytest.MonkeyPatch.context() as patch:
        for name in ("cnn", "lstm"):
            fit, settings = models.DECODERS[name]
            patch.setitem(models.DECODERS, name, (fit, {**settings, "max_epochs": 2}))
        cohort.run(study)
        case.run(study)
        mapping.run(study)
    return study


def test_decoders_find_the_planted_signal(study):
    t = study.table("cohort_decoders")
    assert set(t["patient"]) == {"02", "20"}
    linear = t[(t["decoder"] == "logreg") & (t["split"] == "block")]
    assert (linear["auc"] > 0.8).all()


def test_true_labels_are_among_the_relabelings(study):
    a = study.arrays("cohort_permutation")
    assert a["real"].sum() == 1
    t = study.table("cohort_decoders").query("decoder == 'logreg' and split == 'block'")
    np.testing.assert_allclose(a["bal_acc"][:, a["real"]].ravel(), t["bal_acc"], atol=0.01)


def test_saved_activity_follows_the_blocks(study):
    a = study.arrays("cohort_activity")
    assert a["activity"].shape == (len(a["channels"]), len(a["time"]))
    speech = (a["time"] // BLOCK) % 2 == 1
    change = a["activity"][:, speech].mean(1) - a["activity"][:, ~speech].mean(1)
    planted = np.char.startswith(a["channels"].astype(str), "T")
    assert change[planted].min() > np.abs(change[~planted]).max()


def test_the_signal_is_found_in_the_channels_that_hold_it(study):
    t = study.table("case_electrodes")
    by_region = t.groupby("region")["auc"].mean()
    assert by_region["temporal"] > by_region.drop("temporal").max()
    m = study.table("case_mapping").set_index("channel")
    planted = m.index.str.startswith("T")
    assert m.loc[planted, "r_timing"].min() > m.loc[~planted, "r_timing"].max()


def test_output_follows_the_words(study):
    t = summary.coverage_table(study.table("case_predictions")).set_index("words")
    assert t.loc["over 2/3", "logreg"] > t.loc["music", "logreg"]
    assert study.table("case_pauses").set_index("channels").loc["temporal", "auc"] > 0.8


def test_figures_and_summary_come_from_the_saved_results(study):
    before = {p: p.stat().st_mtime for p in (study.results / "tables").iterdir()}
    again = Study(study.config, study.results, study.cache, study.root.parent)
    drawn = plots.draw_all(again)
    # The brain maps need the electrode positions, which come from the MRI scans
    assert set(drawn) == {f.__name__ for f in plots.FIGURES} - {"brain_map", "mapping"}
    text = summary.write(again).read_text()
    assert "Every patient" in text and "nan" not in text
    assert before == {p: p.stat().st_mtime for p in (study.results / "tables").iterdir()}


def test_the_result_does_not_depend_on_the_number_of_workers(tmp_path):
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 8)
    y = groups % 2
    X = rng.normal(size=(len(y), 1, 3, 8)).astype(np.float32) + y[:, None, None, None]
    blocks = pd.DataFrame({"label": np.arange(6) % 2})
    folds = signals.speech_block_folds(blocks.assign(label=1))
    jobs = [(X, y, groups, folds, "logreg"), (X, y, groups, folds, "logreg", 1)]
    found = [
        Study(results=tmp_path / "r", cache=tmp_path / "c", workers=n).cross_validate(jobs)
        for n in (1, 2)
    ]
    direct = models.cross_validate(*jobs[0])[0]
    for (one, _), (two, _) in zip(*found, strict=True):
        np.testing.assert_array_equal(one, two)
        np.testing.assert_array_equal(one, direct)


def test_area_statistics_count_each_patient_once(tmp_path):
    study = Study(results=tmp_path / "results", cache=tmp_path / "cache")
    rng = np.random.default_rng(0)
    rows = []
    for k in range(12):
        for area, auc, n in (("STG", 0.8, 5), ("frontal", 0.5, 4), ("occipital", 0.9, 2)):
            for i in range(n):
                value = auc + 0.02 * rng.normal()
                rows.append((f"{k:02d}", f"{area}{i}", area, value))
    table = pd.DataFrame(rows, columns=["patient", "channel", "area", "auc"])
    study.save_table("electrodes", table[["patient", "channel", "area"]])
    study.save_table("cohort_electrodes", table[["patient", "channel", "auc"]])
    found, values = summary.area_table(study, "auc", 0.5)
    found = found.set_index("area")
    assert list(found.index) == ["STG", "frontal"]  # two electrodes per patient are too few
    assert found.loc["STG", "patients"] == len(values["STG"]) == 12
    assert found.loc["STG", "sig"] and not found.loc["frontal", "sig"]
    assert set(found.index) <= set(anatomy.AREAS)


def test_patients_with_misplaced_electrodes_get_no_areas(data_folder, tmp_path, monkeypatch):
    study = Study(
        Config.smoke(patients=("02", "20")), tmp_path / "r", tmp_path / "c", data_folder, workers=1
    )
    aside = {"02": 130.0, "20": 0.0}  # mm by which the positions miss a brain 120 mm wide

    def match(study, sub, fs_dir):
        affine = np.eye(4)
        affine[0, 3] = -aside[sub]
        return affine, 0.6

    fakes = {
        "fsaverage": lambda root: None,
        "label_points": lambda xyz, fs_dir: (["precentral"] * len(xyz), None),
        "snap_to_surface": lambda xyz, fs_dir: np.clip(xyz, -60, 60),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(anatomy, name, fake)
    monkeypatch.setattr(anatomy_stage, "_register", match)
    anatomy_stage.run(study)
    assert set(study.table("electrodes")["patient"]) == {"20"}
    assert study.table("registration").set_index("patient")["used"].to_dict() == {
        "02": False,
        "20": True,
    }
