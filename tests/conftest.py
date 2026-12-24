"""A made-up dataset in the layout of ds003688, small enough to run the whole study on."""

import numpy as np
import pandas as pd
import pytest

from ieegspeech.dataset import DATASET

RATE = 512
BLOCK = 6.0  # seconds
FILM_START = 0.5
GRIDS = {"T": 4, "P": 2, "F": 1, "Oc": 1}
PHONES = ["p", "a", "s", "ɛi"]


def write_brainvision(path, data, names):
    """Write (channels, samples) in microvolts as a BrainVision file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data.T.astype("<f4").tofile(path.with_suffix(".eeg"))
    marker = path.with_suffix(".vmrk")
    marker.write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\n"
        f"Codepage=UTF-8\nDataFile={path.stem}.eeg\n\n[Marker Infos]\n"
        "Mk1=New Segment,,1,1,0,20200101000000000000\n"
    )
    lines = [
        "Brain Vision Data Exchange Header File Version 1.0\n",
        "[Common Infos]",
        "Codepage=UTF-8",
        f"DataFile={path.stem}.eeg",
        f"MarkerFile={marker.name}",
        "DataFormat=BINARY",
        "DataOrientation=MULTIPLEXED",
        f"NumberOfChannels={len(names)}",
        f"SamplingInterval={1e6 / RATE}\n",
        "[Binary Infos]",
        "BinaryFormat=IEEE_FLOAT_32\n",
        "[Channel Infos]",
        *[f"Ch{i + 1}={name},,1,µV" for i, name in enumerate(names)],
    ]
    path.with_suffix(".vhdr").write_text("\n".join(lines) + "\n")


def make_words(rng):
    """Words of 0.7 s with pauses of 1 s inside the speech blocks, in film time."""
    onsets = []
    for k in range(6):
        start = (2 * k + 1) * BLOCK
        t = start + rng.uniform(0.2, 0.6)
        while t + 0.7 < start + BLOCK:
            onsets.append(t)
            t += 1.7
    return np.array(onsets)


def make_patient(root, sub, words, rng, tasks=("film",), run=1):
    """Temporal channels gain high-frequency power while a word is spoken. The others are noise."""
    folder = root / f"sub-{sub}" / "ses-iemu" / "ieeg"
    names = [f"{g}{i + 1}" for g, n in GRIDS.items() for i in range(n)] + ["T9", "EMG1", "TRIG1"]
    groups = [g for g, n in GRIDS.items() for _ in range(n)] + ["T", "n/a", "n/a"]
    kinds = ["ECOG"] * (len(names) - 2) + ["EMG", "TRIG"]
    status = ["good"] * (len(names) - 3) + ["bad", "good", "good"]
    for task in tasks:
        seconds = FILM_START + 13 * BLOCK + 1 if task == "film" else 61
        t = np.arange(int(seconds * RATE)) / RATE
        data = np.cumsum(rng.normal(size=(len(names), len(t))), axis=1) * 0.5
        data -= data.mean(1, keepdims=True)
        data += rng.normal(size=data.shape) * 5
        if task == "film":
            speaking = np.zeros(len(t))
            for on in words + FILM_START + 0.1:
                speaking[(t >= on) & (t < on + 0.7)] = 1
            for i in range(GRIDS["T"]):
                # The signs cancel in the common average, so the signal stays in these channels
                carrier = (-1) ** i * np.sin(2 * np.pi * (80 + 10 * (i // 2)) * t)
                data[i] += 25 * (0.1 + speaking) * carrier
            onset = FILM_START + BLOCK * np.arange(13)
            kind = ["music" if k % 2 == 0 else "speech" for k in range(13)]
            events = pd.DataFrame({"onset": onset, "duration": BLOCK, "trial_type": kind})
        else:
            events = pd.DataFrame({"onset": [0.0], "duration": [60.0], "trial_type": ["rest"]})
        stem = f"sub-{sub}_ses-iemu_task-{task}_acq-clinical_run-{run}"
        write_brainvision(folder / f"{stem}_ieeg.vhdr", data, names)
        table = pd.DataFrame({"name": names, "type": kinds, "group": groups, "status": status})
        table.to_csv(folder / f"{stem}_channels.tsv", sep="\t", index=False)
        name = f"sub-{sub}_ses-iemu_task-{task}_run-{run}_events.tsv"
        events.to_csv(folder / name, sep="\t", index=False)
    xyz = pd.DataFrame(rng.uniform(-60, 60, (len(names), 3)), columns=["x", "y", "z"])
    xyz.insert(0, "name", names)
    path = folder / f"sub-{sub}_ses-iemu_acq-clinical_electrodes.tsv"
    xyz.to_csv(path, sep="\t", index=False)


@pytest.fixture(scope="session")
def data_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    root = folder / DATASET
    rng = np.random.default_rng(0)
    words = make_words(rng)
    make_patient(root, "20", words, rng, tasks=("film", "rest"))
    make_patient(root, "02", words, rng, run=2)
    sound = root / "stimuli" / "annotations" / "sound"
    sound.mkdir(parents=True)
    tables = {
        "words": pd.DataFrame({"onset": words, "offset": words + 0.7, "item": "woord"}),
        "sentences": pd.DataFrame({"onset": words, "offset": words + 0.7, "item": "zin"}),
        "syllables": pd.DataFrame({"onset": words, "offset": words + 0.35, "item": "woord"}),
    }
    starts = (words[:, None] + 0.175 * np.arange(4)).ravel()
    items = np.tile(PHONES, len(words))
    tables["phonemes"] = pd.DataFrame({"onset": starts, "offset": starts + 0.175, "item": items})
    for level, table in tables.items():
        table.to_csv(sound / f"sound_annotation_{level}.tsv", sep="\t", index=False)
    return folder
