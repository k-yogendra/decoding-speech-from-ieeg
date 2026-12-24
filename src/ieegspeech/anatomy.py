"""Where each electrode lies on a standard brain.

The dataset gives electrode positions in the space of the patient's own MRI, without anatomical
labels. The MRI is matched to FreeSurfer's fsaverage template with an affine transform, the
electrodes are moved along, and each one gets the nearest cortical label of the Desikan-Killiany
atlas. An affine match cannot follow every fold of an individual brain, so labels are approximate.

Matching whole heads gives poor results, because the skull and neck then decide the size of the
brain. Here the head only provides the start, and the match is refined on the brain alone.
"""

from pathlib import Path

import mne
import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import binary_dilation, map_coordinates
from scipy.spatial import cKDTree

FS_ROOT = Path("data") / "fs"
SIDES = {"lh": 1000, "rh": 2000}  # first label number of each hemisphere in aparc+aseg

# Atlas labels grouped into the areas used in the results
AREA_OF_LABEL = {
    "superiortemporal": "STG",
    "bankssts": "STG",
    "transversetemporal": "Heschl's gyrus",
    "supramarginal": "supramarginal",
    "middletemporal": "middle and inferior temporal",
    "inferiortemporal": "middle and inferior temporal",
    "fusiform": "middle and inferior temporal",
    "temporalpole": "temporal pole",
    "entorhinal": "temporal pole",
    "parahippocampal": "temporal pole",
    "precentral": "motor and sensory strip",
    "postcentral": "motor and sensory strip",
    "superiorfrontal": "frontal",
    "rostralmiddlefrontal": "frontal",
    "caudalmiddlefrontal": "frontal",
    "parsopercularis": "frontal",
    "parstriangularis": "frontal",
    "parsorbitalis": "frontal",
    "lateralorbitofrontal": "frontal",
    "medialorbitofrontal": "frontal",
    "frontalpole": "frontal",
    "superiorparietal": "parietal",
    "inferiorparietal": "parietal",
    "precuneus": "parietal",
    "lateraloccipital": "occipital",
    "pericalcarine": "occipital",
    "lingual": "occipital",
    "cuneus": "occipital",
}
AREAS = [
    "STG",
    "supramarginal",
    "middle and inferior temporal",
    "temporal pole",
    "motor and sensory strip",
    "frontal",
    "parietal",
    "occipital",
]


def fsaverage(root=FS_ROOT) -> Path:
    """Folder of the fsaverage template. Downloads it on first use."""
    folder = Path(root) / "fsaverage"
    if not (folder / "mri" / "aparc+aseg.mgz").exists():
        Path(root).mkdir(parents=True, exist_ok=True)
        mne.datasets.fetch_fsaverage(subjects_dir=root, verbose="error")
    return folder


def register(t1_path, fs_dir, mm=3.0) -> tuple[np.ndarray, float]:
    """Affine match of a patient's MRI to the template brain. Takes about half a minute.

    Returns the 4x4 matrix from template to patient coordinates, so electrodes go to the template
    with its inverse, and the correlation of the two images inside the template brain. The match
    is refined from two starting sizes and the better correlation wins.
    """
    from dipy.align.imaffine import transform_centers_of_mass
    from dipy.align.transforms import AffineTransform3D, RigidTransform3D, TranslationTransform3D

    template = nib.load(Path(fs_dir) / "mri" / "T1.mgz")
    atlas = nib.load(Path(fs_dir) / "mri" / "aparc+aseg.mgz")
    brain = nib.Nifti1Image((np.asarray(atlas.dataobj) > 0).astype(np.float32), atlas.affine)
    patient = nib.load(t1_path)
    fixed, moving = _resample(template, mm), _resample(patient, mm)
    mask = binary_dilation(_resample(brain, mm).get_fdata() > 0.5, iterations=2)
    fixed_data, moving_data = fixed.get_fdata(), moving.get_fdata()
    fixed_data = np.clip(fixed_data / np.percentile(fixed_data[mask], 99), 0, 1.2)
    inside = moving_data[moving_data > 0]
    moving_data = np.clip(moving_data / np.percentile(inside, 99), 0, 1.2)
    images = (fixed_data, fixed.affine, moving_data, moving.affine)

    head = transform_centers_of_mass(*images).affine
    head = _optimize(TranslationTransform3D(), images, head)
    head = _optimize(RigidTransform3D(), images, head)
    centre = apply_affine(fixed.affine, np.argwhere(mask).mean(0))
    best = (None, -np.inf)
    for start in (_optimize(AffineTransform3D(), images, head), _shrink(head, centre, 1.12)):
        affine = _optimize(RigidTransform3D(), images, start, mask)
        affine = _optimize(AffineTransform3D(), images, affine, mask)
        correlation = _brain_correlation(patient, template, atlas, affine)
        if correlation > best[1]:
            best = (affine, correlation)
    return best


def _resample(image, mm):
    from nibabel.processing import resample_to_output

    data = np.asarray(image.dataobj, dtype=np.float32).squeeze()
    return resample_to_output(nib.Nifti1Image(data, image.affine), (mm,) * 3, order=1)


def _optimize(transform, images, start, mask=None):
    """Maximize the mutual information of the two images, inside a mask if there is one."""
    from dipy.align.imaffine import AffineRegistration, MutualInformationMetric

    fixed, fixed_affine, moving, moving_affine = images
    optimizer = AffineRegistration(
        metric=MutualInformationMetric(nbins=32),
        level_iters=[1000, 300, 100],
        sigmas=[3, 1, 0],
        factors=[4, 2, 1],
        verbosity=0,
    )
    result = optimizer.optimize(
        fixed,
        moving,
        transform,
        None,
        static_grid2world=fixed_affine,
        moving_grid2world=moving_affine,
        starting_affine=start,
        static_mask=None if mask is None else mask.astype(np.int32),
    )
    return result.affine


def _shrink(affine, centre, factor):
    """The same match for a patient brain that is smaller than the template by `factor`."""
    out = affine.copy()
    out[:3, :3] = affine[:3, :3] / factor
    out[:3, 3] = apply_affine(affine, centre) - out[:3, :3] @ centre
    return out


def _brain_correlation(patient, template, atlas, affine, step=3):
    """Correlation of the patient's image and the template at every third voxel of the brain."""
    brain = np.asarray(atlas.dataobj)[::step, ::step, ::step] > 0
    voxels = np.argwhere(brain) * step
    world = apply_affine(affine, apply_affine(template.affine, voxels))
    at = apply_affine(np.linalg.inv(patient.affine), world)
    data = np.asarray(patient.dataobj, dtype=float).squeeze()
    values = map_coordinates(data, at.T, order=1)
    return float(np.corrcoef(values, np.asarray(template.dataobj)[tuple(voxels.T)])[0, 1])


def to_template(xyz, affine):
    """Patient coordinates to template coordinates, both in mm."""
    return apply_affine(np.linalg.inv(affine), xyz)


def label_points(xyz, fs_dir):
    """Nearest cortical label of each template position in its own hemisphere, and the distance."""
    atlas = nib.load(Path(fs_dir) / "mri" / "aparc+aseg.mgz")
    volume = np.asarray(atlas.dataobj)
    names = {number: name for name, number in mne.read_freesurfer_lut()[0].items()}
    labels = np.empty(len(xyz), dtype=object)
    distance = np.full(len(xyz), np.nan)
    left = np.asarray(xyz)[:, 0] < 0
    for side, members in (("lh", left), ("rh", ~left)):
        if not members.any():
            continue
        low = SIDES[side]
        voxels = np.argwhere((volume > low) & (volume < low + 36))
        tree = cKDTree(apply_affine(atlas.affine, voxels))
        distance[members], nearest = tree.query(np.asarray(xyz)[members])
        numbers = volume[tuple(voxels[nearest].T)]
        labels[members] = [names[n].split("-")[-1] for n in numbers]
    return labels, distance


def area_of(labels):
    return [AREA_OF_LABEL.get(name, "other") for name in labels]


def pial_surface(fs_dir, side="lh"):
    """Vertices, triangles and sulcal depth of the template's outer cortical surface."""
    surf = Path(fs_dir) / "surf"
    vertices, triangles = nib.freesurfer.read_geometry(surf / f"{side}.pial")
    return vertices, triangles, nib.freesurfer.read_morph_data(surf / f"{side}.sulc")


def snap_to_surface(xyz, fs_dir):
    """Nearest point of the outer surface in the electrode's own hemisphere."""
    xyz = np.asarray(xyz, dtype=float)
    out = xyz.copy()
    for side, members in (("lh", xyz[:, 0] < 0), ("rh", xyz[:, 0] >= 0)):
        if members.any():
            vertices = pial_surface(fs_dir, side)[0]
            out[members] = vertices[cKDTree(vertices).query(xyz[members])[1]]
    return out
