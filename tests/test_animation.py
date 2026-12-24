"""The animation, on a made-up brain in the shape of an egg."""

import shutil

import numpy as np
import pandas as pd
import pytest

from ieegspeech import anatomy, animation
from ieegspeech.experiments.cohort import ACTIVITY_SCALE
from ieegspeech.study import Study

SPOT = np.array([-50.0, 10.0, 5.0])  # where the made-up patients respond to speech


def egg(fs_dir=None, side="lh"):
    """A closed surface with outward normals, and about as many points as the template brain."""
    n, m = 200, 400
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, m), indexing="ij")
    ball = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], axis=-1)
    vertices = ball.reshape(-1, 3) * [30, 80, 50] + [-32, 0, 0]
    corner = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    lower = np.c_[corner, corner + m, corner + m + 1]
    upper = np.c_[corner, corner + m + 1, corner + 1]
    return vertices, np.r_[lower, upper], np.zeros(len(vertices))


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(anatomy, "pial_surface", egg)
    monkeypatch.setattr(anatomy, "fsaverage", lambda root: None)
    study = Study(results=tmp_path / "results", cache=tmp_path / "cache", workers=1)
    rng = np.random.default_rng(0)
    patients = np.repeat(["02", "03", "05", "06"], 10)
    channels = np.array([f"E{i}" for i in range(40)])
    near = np.arange(40) % 10 < 5
    xyz = np.where(near[:, None], SPOT, SPOT - [0, 60, 0]) + rng.normal(size=(40, 3))
    table = pd.DataFrame(xyz, columns=["x", "y", "z"])
    study.save_table("electrodes", table.assign(patient=patients, channel=channels))
    time = np.arange(0, 390.5, 0.5)
    speech = (time // 30) % 2 == 1
    activity = np.where(near[:, None] & speech, 1.0, -0.5) * ACTIVITY_SCALE
    order = rng.permutation(40)  # the two files need not list the electrodes in the same order
    study.save_arrays(
        "cohort_activity",
        patients=patients[order],
        channels=channels[order],
        time=time,
        activity=activity[order].astype(np.int8),
    )
    output = np.tile(np.where(speech, 0.8, 0.2), (4, 1))
    study.save_arrays("cohort_traces", patients=np.unique(patients), time=time, p=output)
    return study


def test_every_patient_has_one_vote():
    patients = np.array(["02"] * 9 + ["03"])
    average, coverage = animation.patient_average(np.zeros((1, 3)), np.zeros((10, 3)), patients)
    assert (average @ (patients == "02")).item() == pytest.approx(0.5)
    assert coverage.item() == pytest.approx(0.5)


def test_a_single_patient_makes_no_glow():
    points = np.array([[0.0, 0, 0], [500.0, 0, 0]])
    average, coverage = animation.patient_average(points, np.zeros((5, 3)), np.array(["02"] * 5))
    assert not coverage.any()
    assert np.isfinite(average.toarray()).all()


def test_the_side_view_shows_the_outer_surface(monkeypatch):
    monkeypatch.setattr(anatomy, "pial_surface", egg)
    points, inside, extent = animation.side_view(None, width=120)
    assert inside.sum() == len(points)
    assert inside.mean() == pytest.approx(np.pi / 4, abs=0.05)  # an ellipse in its box
    assert points[:, 0].max() < -30 and points[:, 0].min() == pytest.approx(-62, abs=0.5)
    assert extent == pytest.approx((-80, 80, -50, 50), abs=0.5)


def test_the_glow_sits_where_the_patients_respond_to_speech(study):
    movie = animation.Movie(study, "dark", dpi=60)
    points, *_ = animation.side_view(None, width=264)
    speech, music = (movie.average @ movie.activity[:, 2 * t] for t in (45, 75))
    seen = movie.coverage > 0.5
    here = np.linalg.norm(points[:, 1:] - SPOT[1:], axis=1) < 4
    assert seen[here].all()
    assert (speech[here] > 0.9).all() and (music[here] < 0).all()
    assert (speech[seen & (points[:, 1] < -30)] < 0).all()
    assert np.abs(movie.frame(45.0).astype(int) - movie.frame(75.0)).max() > 100
    np.testing.assert_array_equal(movie.frame(45.0), movie.frame(45.0))
    movie.close()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_files_are_written(study, monkeypatch):
    monkeypatch.setattr(animation, "FILM", 60.0)
    written = animation.animate(study, "light", video=True) + [animation.card(study)]
    assert [p.name for p in written] == ["brain_light.mp4", "brain_light.png", "card.png"]
    assert all(p.stat().st_size > 1000 for p in written)
