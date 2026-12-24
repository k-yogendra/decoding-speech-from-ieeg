"""The recordings: download from OpenNeuro, file locations and loaders.

The data are OpenNeuro ds003688 v1.0.7 (Berezutskaya et al. 2022, CC0). Patients with implanted
electrodes watched a 6.5 minute film of 13 blocks of 30 s that alternate between music and speech.
`manifest.csv` lists every file the study needs with its size and SHA-256 hash. Files keep their
BIDS paths below `data/ds003688/`.
"""

import csv
import hashlib
import http.client
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import mne
import pandas as pd

DATASET = "ds003688"
HOST, BUCKET = "s3.amazonaws.com", "openneuro.org"
ROOT = Path("data") / DATASET
PART = 4_000_000  # bytes fetched per request
MIN_SPEED = 100_000  # bytes per second. Slower connections are replaced.
CASE = "20"  # the patient of the detailed case study
BIDS_TYPES = {
    "ECOG": "ecog",
    "SEEG": "seeg",
    "EEG": "eeg",
    "EOG": "eog",
    "ECG": "ecg",
    "EMG": "emg",
    "MISC": "misc",
    "TRIG": "misc",
}

_thread = threading.local()


# ------------------------------------------------------------------ download


def manifest() -> list[dict]:
    """Every file of the study as a dict with `path`, `bytes` and `sha256`."""
    text = resources.files("ieegspeech").joinpath("manifest.csv").read_text()
    rows = list(csv.DictReader(text.splitlines()))
    for row in rows:
        row["bytes"] = int(row["bytes"])
    return rows


def cohort() -> list[str]:
    """The patients in the manifest, such as '02'. All have a surface grid and saw the film."""
    subs = {r["path"][4:6] for r in manifest() if r["path"].startswith("sub-")}
    return sorted(subs)


def files_for(subs) -> list[dict]:
    """Manifest rows of the given patients plus the files shared by all patients."""
    keep = tuple(f"sub-{s}/" for s in subs)
    return [r for r in manifest() if not r["path"].startswith("sub-") or r["path"].startswith(keep)]


def _sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _part_files(row: dict, root: Path) -> list[tuple[Path, int, int]]:
    """The parts a file is fetched in, as (temporary file, first byte, number of bytes)."""
    dest = Path(root) / row["path"]
    return [
        (dest.with_name(f"{dest.name}.part{k:04d}"), start, min(PART, row["bytes"] - start))
        for k, start in enumerate(range(0, max(row["bytes"], 1), PART))
    ]


class SlowConnection(OSError):
    """Raised to give up on a connection that delivers less than `MIN_SPEED`."""


def _read_range(path: str, start: int, size: int, min_speed: float) -> bytes:
    """Read part of a file over this thread's connection, which stays open for the next part."""
    connection = getattr(_thread, "connection", None)
    if connection is None:
        connection = _thread.connection = http.client.HTTPSConnection(HOST, timeout=15)
    connection.request("GET", path, headers={"Range": f"bytes={start}-{start + size - 1}"})
    reply = connection.getresponse()
    if reply.status != 206:
        raise OSError(f"{path}: the server answered {reply.status} {reply.reason}")
    data, begun = bytearray(), time.monotonic()
    while piece := reply.read1(1 << 16):
        data += piece
        seconds = time.monotonic() - begun
        if seconds > 3 and len(data) / seconds < min_speed:
            raise SlowConnection(f"{path}: {len(data) / seconds / 1e3:.0f} kB/s")
    if len(data) != size:
        raise OSError(f"{path}: expected {size} bytes, got {len(data)}")
    return bytes(data)


def _fetch_part(row: dict, part: Path, start: int, size: int, attempts: int = 12) -> None:
    """Fetch one part. Routes to the server differ a lot in speed, so a slow connection is closed
    and opened again. The limit is halved with each of the last attempts, so that a slow network
    still gets through."""
    if part.exists() and part.stat().st_size == size:
        return
    if size == 0:
        part.touch()
        return
    path = f"/{BUCKET}/{DATASET}/{urllib.parse.quote(row['path'])}"
    for attempt in range(attempts):
        try:
            min_speed = MIN_SPEED / 2 ** max(0, attempt - attempts // 2)
            data = _read_range(path, start, size, min_speed)
            part.write_bytes(data)
            return
        except (OSError, http.client.HTTPException) as error:
            _thread.__dict__.pop("connection", None)
            if attempt == attempts - 1:
                raise
            if not isinstance(error, SlowConnection):
                time.sleep(min(2**attempt, 20))


def _join_parts(row: dict, root: Path) -> None:
    """Put the parts together, check the hash and give the file its final name."""
    dest = Path(root) / row["path"]
    parts = [part for part, _, _ in _part_files(row, root)]
    whole = dest.with_name(dest.name + ".joined")
    with open(whole, "wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    if row.get("sha256") and _sha256(whole) != row["sha256"]:
        whole.unlink()
        for part in parts:
            part.unlink()
        raise OSError(f"{row['path']}: the SHA-256 hash does not match, please download again")
    whole.replace(dest)
    for part in parts:
        part.unlink()


def download(subs=(CASE,), root: Path = ROOT, connections: int = 16) -> None:
    """Fetch the files of the given patients.

    Files that are there with the right size are skipped. The others are fetched in small parts
    over several connections, so an interrupted download goes on where it stopped.
    """
    rows = files_for(subs)
    missing = []
    for row in rows:
        dest = Path(root) / row["path"]
        if not (dest.exists() and dest.stat().st_size == row["bytes"]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            missing.append(row)
    size = sum(r["bytes"] for r in missing) / 1e6
    print(f"{len(rows)} files, {len(missing)} to download ({size:,.0f} MB)", flush=True)
    with ThreadPoolExecutor(connections) as pool:
        jobs = [[pool.submit(_fetch_part, r, *p) for p in _part_files(r, root)] for r in missing]
        for row, parts in zip(missing, jobs, strict=True):
            for part in parts:
                part.result()
            _join_parts(row, root)


# ------------------------------------------------------------------ files and loaders


def _one(folder: Path, pattern: str) -> Path:
    """The single file that matches. Some patients have their only film run stored as run 2."""
    hits = sorted(folder.glob(pattern))
    if not hits:
        raise FileNotFoundError(
            f"no {pattern} in {folder}. Run `ieegspeech download` first to fetch the recordings."
        )
    return hits[0]


def bids_paths(sub: str = CASE, root: Path = ROOT, task: str = "film") -> dict:
    root = Path(root)
    ieeg = root / f"sub-{sub}" / "ses-iemu" / "ieeg"
    run = f"sub-{sub}_ses-iemu_task-{task}_acq-clinical_run-*"
    vhdr = _one(ieeg, f"{run}_ieeg.vhdr")
    number = vhdr.name.split("run-")[1][0]
    anat = root / f"sub-{sub}" / "ses-mri3t" / "anat"
    return {
        "vhdr": vhdr,
        "channels": _one(ieeg, f"{run}_channels.tsv"),
        "events": ieeg / f"sub-{sub}_ses-iemu_task-{task}_run-{number}_events.tsv",
        "electrodes": ieeg / f"sub-{sub}_ses-iemu_acq-clinical_electrodes.tsv",
        "t1": anat / f"sub-{sub}_ses-mri3t_run-1_T1w.nii.gz",
    }


def load_raw(sub: str = CASE, root: Path = ROOT, task: str = "film"):
    """A run ('film' or 'rest') as an MNE Raw, plus the channels table indexed by channel name.

    BrainVision files store every channel as EEG, so the channel types and the bad channels are
    set from `channels.tsv`.
    """
    paths = bids_paths(sub, root, task)
    raw = mne.io.read_raw_brainvision(paths["vhdr"], preload=True, verbose="error")
    channels = pd.read_csv(paths["channels"], sep="\t")
    channels = channels[channels["name"].isin(raw.ch_names)].set_index("name")
    raw.set_channel_types(channels["type"].map(BIDS_TYPES).to_dict(), verbose="error")
    raw.info["bads"] = channels.index[channels["status"] == "bad"].tolist()
    return raw, channels


def load_electrodes(sub: str = CASE, root: Path = ROOT) -> pd.DataFrame:
    """Electrode x, y, z in mm in the space of the patient's own MRI, indexed by channel name."""
    return pd.read_csv(bids_paths(sub, root)["electrodes"], sep="\t").set_index("name")


def load_blocks(sub: str = CASE, root: Path = ROOT) -> pd.DataFrame:
    """The 13 film blocks, named M1 S1 M2 ... M7, with label 1 for speech and 0 for music."""
    events = pd.read_csv(bids_paths(sub, root)["events"], sep="\t")
    blocks = events[events["trial_type"].isin(["speech", "music"])].reset_index(drop=True)
    blocks["label"] = (blocks["trial_type"] == "speech").astype(int)
    blocks["offset"] = blocks["onset"] + blocks["duration"]
    number = blocks.groupby("trial_type").cumcount() + 1
    blocks["name"] = blocks["trial_type"].str[0].str.upper() + number.astype(str)
    return blocks[["name", "trial_type", "label", "onset", "offset", "duration"]]


def load_annotation(blocks: pd.DataFrame, root: Path = ROOT, level: str = "words") -> pd.DataFrame:
    """Onset and offset of every word, syllable, phoneme or sentence, in recording time.

    The annotations count from the start of the film. That is the onset of the first block, about
    a second into the recording, so it is added here.
    """
    folder = Path(root) / "stimuli" / "annotations" / "sound"
    table = pd.read_csv(folder / f"sound_annotation_{level}.tsv", sep="\t")
    table[["onset", "offset"]] += blocks["onset"].iloc[0]
    return table
