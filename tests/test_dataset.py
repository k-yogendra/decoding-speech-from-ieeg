import hashlib

import pytest

from ieegspeech import dataset


def test_manifest_covers_the_46_patients():
    rows = dataset.manifest()
    assert len(dataset.cohort()) == 46
    assert dataset.CASE in dataset.cohort()
    for sub in dataset.cohort():
        names = [r["path"] for r in rows if r["path"].startswith(f"sub-{sub}/")]
        assert sum(n.endswith("task-film_acq-clinical_run-1_ieeg.eeg") for n in names) <= 1
        assert any("task-film" in n and n.endswith("_ieeg.eeg") for n in names)
        assert any(n.endswith("_electrodes.tsv") for n in names)
    assert all(len(r["sha256"]) == 64 and r["bytes"] >= 0 for r in rows)


def test_one_patient_needs_only_its_own_files():
    paths = [r["path"] for r in dataset.files_for(["20"])]
    assert {p[:6] for p in paths if p.startswith("sub-")} == {"sub-20"}
    assert any("sound_annotation_words" in p for p in paths)


@pytest.fixture
def fake_server(monkeypatch):
    """Serves one file of 10 bytes in parts of 4 and records the requests."""
    content = b"0123456789"
    row = {"path": "a/b.eeg", "bytes": 10, "sha256": hashlib.sha256(content).hexdigest()}
    requests = []

    def read_range(path, start, size, min_speed):
        requests.append(start)
        if requests.count(8) == 1 and start == 8:
            raise dataset.SlowConnection("the first try of the last part is slow")
        return content[start : start + size]

    monkeypatch.setattr(dataset, "PART", 4)
    monkeypatch.setattr(dataset, "files_for", lambda subs: [row])
    monkeypatch.setattr(dataset, "_read_range", read_range)
    return row, requests


def test_download_joins_the_parts_and_resumes(tmp_path, fake_server):
    row, requests = fake_server
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.eeg.part0001").write_bytes(b"4567")  # left by an earlier attempt
    dataset.download(root=tmp_path)
    assert (tmp_path / "a" / "b.eeg").read_bytes() == b"0123456789"
    assert sorted(requests) == [0, 8, 8]
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["b.eeg"]
    dataset.download(root=tmp_path)
    assert len(requests) == 3  # nothing is fetched twice


def test_download_refuses_a_file_with_the_wrong_hash(tmp_path, fake_server):
    row, _ = fake_server
    row["sha256"] = "0" * 64
    with pytest.raises(OSError, match="SHA-256"):
        dataset.download(root=tmp_path)
    assert not list((tmp_path / "a").iterdir())
