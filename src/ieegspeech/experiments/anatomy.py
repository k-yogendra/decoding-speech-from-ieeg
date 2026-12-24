"""Place every electrode of every patient on the template brain and name its area."""

import numpy as np
import pandas as pd

from .. import anatomy, dataset
from ..study import Study

# In sub-41 the published positions lie about 3 cm outside the brain in the patient's own MRI scan.
# A patient whose electrodes are typically this far from the cortex gets no areas.
MAX_SURFACE_MM = 10.0


def run(study: Study):
    fs_dir = anatomy.fsaverage(study.fs_root)
    patients = study.config.patients
    matches = study.map(_register, [(study, sub, fs_dir) for sub in patients])
    electrodes, quality = [], []
    for sub, match in zip(patients, matches, strict=True):
        if match is None:
            print(f"sub-{sub} has no MRI scan, so its electrodes get no area")
            continue
        affine, correlation = match
        channels = study.recording(sub).channels
        xyz = dataset.load_electrodes(sub, study.root).loc[channels, ["x", "y", "z"]]
        xyz = xyz.apply(pd.to_numeric, errors="coerce").values
        placed = np.isfinite(xyz).all(1)
        template = anatomy.to_template(xyz[placed], affine)
        labels, _ = anatomy.label_points(template, fs_dir)
        gap = np.linalg.norm(template - anatomy.snap_to_surface(template, fs_dir), axis=1)
        table = pd.DataFrame(template, columns=["x", "y", "z"])
        table.insert(0, "channel", channels[placed])
        table.insert(0, "patient", sub)
        table["label"], table["area"] = labels, anatomy.area_of(labels)
        table["surface_mm"] = gap
        used = np.median(gap) <= MAX_SURFACE_MM
        if used:
            electrodes.append(table)
        else:
            print(
                f"sub-{sub} is left out, its electrodes are {np.median(gap):.0f} mm off the brain"
            )
        quality.append(
            {
                "patient": sub,
                "correlation": correlation,
                "scale": np.cbrt(1 / np.linalg.det(affine[:3, :3])),
                "surface_mm": np.median(gap),
                "electrodes": placed.sum(),
                "used": used,
            }
        )
    study.save_table("electrodes", pd.concat(electrodes))
    study.save_table("registration", quality)


def _register(study, sub, fs_dir):
    """The match of one patient, computed once and then read from the cache."""
    path = study.cache / f"registration-{sub}.npz"
    t1 = dataset.bids_paths(sub, study.root)["t1"]
    if not t1.exists():
        return None
    if not path.exists():
        affine, correlation = anatomy.register(t1, fs_dir)
        np.savez(path, affine=affine, correlation=correlation)
    with np.load(path) as f:
        return f["affine"], float(f["correlation"])
