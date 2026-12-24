"""Brain activity of all patients during the film, as an animation for web pages.

Everybody watched the same film, so the recordings can be played in step on one brain. Needs the
`ffmpeg` program and the template brain, but not the recordings.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage
from scipy.spatial import cKDTree

from . import anatomy, plots
from .experiments.cohort import ACTIVITY_SCALE
from .study import Study

BLOCK, FILM = 30.0, 390.0  # seconds
REACH = 6.0  # mm, width of the average over neighbouring electrodes
SMOOTH = 0.75  # s, width of the average over time
FULL = 0.8  # activity in standard deviations that gives the brightest colour
SURFACE_X = 25.0  # mm from the midline. Electrodes closer to it lie on the inner surface.
SIZE = (9, 6)  # inches

THEMES = {
    "dark": {
        "back": "#0d1117",
        "ink": "#e9eef4",
        "soft": "#9ca8b8",
        "faint": "#2b3543",
        "glow": ["#1d4f8f", "#4f9cf0", "#a9d4ff", "#ffffff"],
        "tone": {"base": 0.10, "light": 0.24, "fold": 0.04, "tint": (0.93, 1.0, 1.12)},
    },
    "light": {
        "back": "#ffffff",
        "ink": "#131a24",
        "soft": "#5a6678",
        "faint": "#d5dde6",
        "glow": ["#a9cdf5", "#2a78d6", "#0b3a7a"],
        "tone": {"base": 0.66, "light": 0.30, "fold": 0.04, "tint": (1.0, 1.0, 1.0)},
    },
}


def side_view(fs_dir, width=440):
    """The visible point of the left hemisphere behind every pixel of a side view.

    Returns the points, the mask of pixels that show the brain, and the extent of the picture.
    """
    vertices = anatomy.pial_surface(fs_dir, "lh")[0]
    low, high = vertices[:, 1:].min(0), vertices[:, 1:].max(0)
    size = np.array([width, round(width * (high[1] - low[1]) / (high[0] - low[0]))])
    column, row = np.round((vertices[:, 1:] - low) / (high - low) * (size - 1)).astype(int).T
    depth = np.full(size[::-1], np.inf)
    np.minimum.at(depth, (row, column), vertices[:, 0])
    depth = ndimage.minimum_filter(depth, 1 + 2 * round(width / 440))
    known = np.isfinite(depth)
    inside = ndimage.binary_fill_holes(known)
    nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    depth = depth[tuple(nearest)]
    y, z = np.meshgrid(*(np.linspace(a, b, n) for a, b, n in zip(low, high, size, strict=True)))
    points = np.c_[depth[inside], y[inside], z[inside]]
    return points, inside, (low[0], high[0], low[1], high[1])


def patient_average(points, xyz, patients, reach=REACH):
    """Weights that average electrodes near each point, with one vote per patient.

    Returns a matrix (points, electrodes) and the coverage of each point. The coverage is 0 where
    a single patient has electrodes and 1 where about three or more do.
    """
    near = cKDTree(points).sparse_distance_matrix(cKDTree(xyz), 3 * reach, output_type="coo_matrix")
    weight = np.exp(-(near.data**2) / (2 * reach**2))
    weight = sparse.csc_matrix((weight, (near.row, near.col)), shape=(len(points), len(xyz)))
    votes, parts = np.zeros(len(points)), []
    for patient in np.unique(patients):
        own = weight @ sparse.diags((patients == patient).astype(float))
        vote = own.max(1).toarray().ravel()
        parts.append(sparse.diags(vote / np.maximum(own.sum(1).A1, 1e-12)) @ own)
        votes += vote
    average = sparse.diags(1 / np.maximum(votes, 1e-12)) @ sum(parts)
    return average.tocsr(), np.clip((votes - 1) / 2, 0, 1)


class Movie:
    """One drawing of the brain that is updated for every moment of the film."""

    def __init__(self, study: Study, theme="dark", end=FILM, dpi=100):
        self.look = THEMES[theme]
        self.end = end
        self._load(study, width=round(4.4 * dpi))
        self._draw(study, dpi)

    def _load(self, study, width):
        a = study.arrays("cohort_activity")
        where = {key: i for i, key in enumerate(zip(a["patients"], a["channels"], strict=True))}
        e = study.table("electrodes")
        rows = np.array([where[key] for key in zip(e["patient"], e["channel"], strict=True)])
        fs_dir = anatomy.fsaverage(study.fs_root)
        xyz = anatomy.snap_to_surface(e[["x", "y", "z"]].values, fs_dir)
        shown = xyz[:, 0] < -SURFACE_X
        self.xyz, self.patients = xyz[shown], e["patient"].values[shown]
        activity = np.clip(a["activity"][rows[shown]] / ACTIVITY_SCALE, -3, 3)
        self.time = a["time"]
        spread = SMOOTH / (self.time[1] - self.time[0])
        self.activity = ndimage.gaussian_filter1d(activity, spread, axis=1)
        points, self.inside, self.extent = side_view(fs_dir, width)
        self.average, self.coverage = patient_average(points, self.xyz, self.patients)
        traces = study.arrays("cohort_traces")
        self.output = np.interp(self.time, traces["time"], traces["p"].mean(0))

    def _draw(self, study, dpi):
        look = self.look
        fonts = {f.name for f in font_manager.fontManager.ttflist}
        self.family = next((f for f in ("Helvetica Neue", "Arial") if f in fonts), "DejaVu Sans")
        self.colour = LinearSegmentedColormap.from_list("glow", look["glow"])
        with plt.rc_context({"font.family": self.family}):
            self.fig = plt.figure(figsize=SIZE, dpi=dpi, facecolor=look["back"])
            ax = self.fig.add_axes([0.05, 0.225, 0.9, 0.735])
            plots.draw_brain(ax, anatomy.fsaverage(study.fs_root), "lh", look["tone"])
            limits = ax.get_xlim(), ax.get_ylim()
            blank = np.zeros((*self.inside.shape, 4))
            style = {"extent": self.extent, "origin": "lower", "interpolation": "bilinear"}
            self.glow = ax.imshow(blank, zorder=2, animated=True, **style)
            ax.set(xlim=limits[0], ylim=limits[1])
            self.dots = ax.scatter(
                *self.xyz[:, 1:].T, s=2.4, color=look["soft"], alpha=0.5, lw=0, animated=True
            )
            self.dots.set_zorder(3)
            lane = self.fig.add_axes([0.05, 0.045, 0.9, 0.17])
            lane.set(xlim=(0, self.end), ylim=(-0.55, 1.4))
            lane.set_axis_off()
            for k in range(round(self.end / BLOCK)):
                gap = self.end / 600
                span = BLOCK * k + gap, BLOCK * (k + 1) - gap
                lane.axvspan(*span, 0, 0.2, color=look["soft" if k % 2 else "faint"], lw=0)
                word, colour = ("speech", "back") if k % 2 else ("music", "soft")
                place = {"ha": "center", "va": "center", "fontsize": 8.5}
                lane.text(BLOCK * (k + 0.5), -0.365, word, color=look[colour], **place)
            lane.plot(self.time, self.output, color=look["faint"], lw=1.4)
            lane.text(
                0,
                1.4,
                f"Probability of speech from the decoder, average of {study_size(study)} patients",
                color=look["soft"],
                fontsize=10,
                va="top",
            )
            (self.line,) = lane.plot([], [], color=look["ink"], lw=1.8, animated=True)
            (self.head,) = lane.plot([], [], "o", ms=6.5, color=look["ink"], animated=True)
            place = {"transform": self.fig.transFigure, "animated": True, "va": "top"}
            self.state = self.fig.text(0.05, 0.955, "", fontsize=24, weight="bold", **place)
            self.fig.text(
                0.95, 0.945, "Left side of the brain", color=look["soft"], fontsize=10, ha="right"
            ).set_va("top")
        self.fig.canvas.draw()
        self.back = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def paint(self, activity, full=FULL) -> np.ndarray:
        """The glow for one activity value per electrode, as an image with transparency."""
        level = np.clip(self.average @ activity / full, 0, 1)
        colour = self.colour(level)
        colour[:, 3] = np.clip(1.7 * level, 0, 0.95) * self.coverage
        picture = np.zeros((*self.inside.shape, 4))
        picture[self.inside] = colour
        return picture

    def frame(self, t: float) -> np.ndarray:
        """The picture at `t` seconds of the film, as (height, width, 3) bytes."""
        k = np.clip(np.interp(t, self.time, np.arange(len(self.time))), 0, len(self.time) - 1)
        i, share = int(k), k - int(k)
        now = self.activity[:, i] * (1 - share)
        now = now + self.activity[:, min(i + 1, len(self.time) - 1)] * share
        self.glow.set_data(self.paint(now))
        speech = int(min(t, FILM - 1e-6) // BLOCK) % 2 == 1
        self.state.set_text("Speech" if speech else "Music")
        self.state.set_color(self.look["ink" if speech else "soft"])
        past = self.time <= t
        self.line.set_data(self.time[past], self.output[past])
        self.head.set_data([t], [np.interp(t, self.time, self.output)])
        self.fig.canvas.restore_region(self.back)
        for artist in (self.glow, self.dots, self.line, self.head, self.state):
            self.fig.draw_artist(artist)
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        plt.close(self.fig)


def card(study: Study, theme="dark") -> Path:
    """A still picture for link previews, 1280 by 640. The glow is the average over all speech."""
    movie = Movie(study, theme, dpi=200)
    look = movie.look
    speech = (movie.time // BLOCK) % 2 == 1
    glow = movie.paint(movie.activity[:, speech].mean(1), FULL / 2)
    movie.close()
    with plt.rc_context({"font.family": movie.family}):
        fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=look["back"])
        ax = fig.add_axes([0.42, 0.06, 0.55, 0.88])
        plots.draw_brain(ax, anatomy.fsaverage(study.fs_root), "lh", look["tone"])
        limits = ax.get_xlim(), ax.get_ylim()
        style = {"extent": movie.extent, "origin": "lower", "interpolation": "bilinear"}
        ax.imshow(glow, zorder=2, **style)
        ax.scatter(*movie.xyz[:, 1:].T, s=2.4, color=look["soft"], alpha=0.5, lw=0, zorder=3)
        ax.set(xlim=limits[0], ylim=limits[1])
        title = "Decoding speech\nfrom intracranial\nEEG"
        fig.text(0.055, 0.8, title, color=look["ink"], fontsize=37, weight="bold", va="top")
        line = f"{study_size(study)} patients, one film.\nAverage brain activity during speech."
        fig.text(0.055, 0.33, line, color=look["soft"], fontsize=18, va="top", linespacing=1.4)
        path = study.results / "animation" / "card.png"
        path.parent.mkdir(exist_ok=True)
        fig.savefig(path, facecolor=look["back"])
        plt.close(fig)
    return path


def study_size(study: Study) -> int:
    return len(study.arrays("cohort_traces")["patients"])


def _encode(frames, rate, path: Path, options):
    """Send the frames to ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("the animation needs the ffmpeg program, see https://ffmpeg.org")
    process = None
    for picture in frames:
        if process is None:
            size = f"{picture.shape[1]}x{picture.shape[0]}"
            source = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(rate), "-i", "-"]
            command = ["ffmpeg", "-y", "-loglevel", "error", *source, *options, str(path)]
            process = subprocess.Popen(command, stdin=subprocess.PIPE)
        process.stdin.write(picture.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg could not write {path}")
    return path


PALETTE = "palettegen=max_colors=64:stats_mode=full"
GIF = ["-loop", "0", "-vf"]
GIF += [f"split[a][b];[a]{PALETTE}[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"]
MP4 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow"]
MP4 += ["-movflags", "+faststart"]


def animate(study: Study, theme="dark", video=False) -> list[Path]:
    """Write a GIF of the first blocks, or a video of the whole film and a still picture."""
    folder = study.results / "animation"
    folder.mkdir(exist_ok=True)
    end, speed, rate, dpi = (FILM, 12, 30, 160) if video else (150.0, 10, 10, 80)
    movie = Movie(study, theme, end, dpi)
    times = np.arange(0, end, speed / rate)
    frames = (movie.frame(t) for t in times)
    name = folder / f"brain_{theme}"
    if video:
        written = [_encode(frames, rate, name.with_suffix(".mp4"), MP4)]
        still = name.with_suffix(".png")
        plt.imsave(still, movie.frame(50.0))
        written.append(still)
    else:
        written = [_encode(frames, rate, name.with_suffix(".gif"), GIF)]
    movie.close()
    return written
