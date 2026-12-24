# Decoding speech from intracranial EEG

[![CI](https://github.com/k-yogendra/decoding-speech-from-ieeg/actions/workflows/ci.yml/badge.svg)](https://github.com/k-yogendra/decoding-speech-from-ieeg/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/models-PyTorch-ee4c2c)
![MNE](https://img.shields.io/badge/signals-MNE-4c9a2a)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Can one second of brain activity tell whether a person is hearing speech or music? This study
answers it in 46 epilepsy patients who had electrodes on the surface of the brain and watched the
same short film. Each decoder is tested only on parts of the film it has never seen.

Built with [PyTorch](https://pytorch.org), [scikit-learn](https://scikit-learn.org) and
[MNE](https://mne.tools), on open recordings from
[OpenNeuro ds003688](https://openneuro.org/datasets/ds003688) [1]. Every number below can be
reproduced with one command.

The full write-up is in [docs/report.md](docs/report.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/animation/brain_dark.gif">
  <img alt="Brain activity of 39 patients and the output of the decoder while the film plays" src="results/animation/brain_light.gif" width="720">
</picture>

Everybody watched the same film, so the recordings can be played in step on one brain. This is the
first 150 s, ten times faster than real time. Grey dots are 2,386 electrodes from 39 patients, and
the brain is blue where high-frequency activity is above its average. The superior temporal gyrus
lights up when people talk. The line below is the output of the decoder for blocks it has not seen.

## Findings

- Speech can be told from music in new parts of the film. A logistic regression reaches a balanced
  accuracy of 76.9 % on average (chance is 50 %) and 92.5 % in the best patient. It beats an
  exact chance level in 45 of 46 patients.
- A small CNN and an LSTM do not help. They score 1.8 and 3.7 points lower. With only 13 blocks
  they memorise the training data.
- The way of testing matters more than the model. A random split into training and test windows
  reports 96.1 %, and gives 95.4 % even in a patient whose decoder fails on unseen blocks (52.8 %).
  Such errors are easy to miss in small data sets [2].
- The decoder follows speech and not only the type of block. Trained inside speech blocks alone,
  it tells words from pauses in 43 of 46 patients.
- The superior temporal gyrus carries most of the information. This area is known to follow speech
  [3].
- One patient is not enough. The patient studied in detail also has a strong response on the
  supramarginal gyrus, and this turns out to be an exception among the 26 patients recorded there.

## Results in 46 patients

![Decoded probability of speech in every patient over the film](results/figures/film.png)

Each row is one patient and each column one moment of the film. White marks at the top show when
words are spoken. The decoder finds the speech blocks in most patients, and its output falls again
when the actors pause.

| Decoder | Balanced accuracy | Lowest and highest | AUC | Blocks correct of 13 |
|---|---:|---:|---:|---:|
| Logistic regression | 76.9 ± 10.4 % | 51 and 92 % | 0.826 | 11.9 |
| CNN | 75.1 ± 10.9 % | 47 and 91 % | 0.814 | 11.8 |
| LSTM | 73.2 ± 10.9 % | 46 and 92 % | 0.782 | 11.5 |
| Logistic regression, random windows | 96.1 ± 3.5 % | 87 and 100 % | 0.989 | |

The table shows the mean and standard deviation over patients. AUC is the chance that a speech
window gets a higher output than a music window. The last row shows the common shortcut that this
study avoids.

![Scores of every patient with two ways of testing, and networks against the linear model](results/figures/cohort_scores.png)

## Where the information is

![Single-electrode scores on the template brain, and averages by area](results/figures/brain_map.png)

Each dot on the brain is one of 3,403 electrodes from 44 patients, coloured by how well it separates
speech from music alone. A single electrode on the superior temporal gyrus (STG) has an average AUC
of 0.687, against 0.556 or less in every other area. STG electrodes also follow the timing of
sentences, syllables and phonemes best.

The report also covers the [methods](docs/report.md#2-methods) and
[one patient in detail](docs/report.md#4-one-patient-in-detail), with the effect of window length,
frequency band and brain region.

## How it works

```text
iEEG recording ─► good electrodes ─► amplitude in 5 bands ─► 1 s windows ─► decoder ─► probability of speech
512 Hz            notch filter,      1 to 120 Hz,            every 0.25 s    linear,
                  common average     64 Hz, log scale                        CNN or LSTM
```

- The film alternates 30 s blocks of music (7) and speech (6). The published timings of all 446
  words are used to check what the decoder follows, and not to train it.
- Every score comes from whole blocks that the decoder has not seen. Penalties, early stopping
  and scaling never touch the test blocks.
- The chance level is exact. The linear decoder is trained and tested on all 1,716 ways to call 6
  of the 13 blocks speech.
- Electrodes are placed on a template brain by matching each patient's MRI scan to it.

## Quick start

The project uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/k-yogendra/decoding-speech-from-ieeg.git
cd decoding-speech-from-ieeg
uv sync
```

Run the tests. They use made-up recordings, so they need no download.

```bash
uv run pytest
```

Redraw every figure and table from the saved results. The brain maps also need the template brain,
which MNE fetches on first use.

```bash
uv run ieegspeech download
uv run ieegspeech figures
```

`download` fetches the recordings of one patient (about 130 MB) from OpenNeuro. With `--all` it
fetches all 46 patients (5.7 GB). An interrupted download goes on where it stopped, and every file
is checked against its SHA-256 hash.

```bash
uv run ieegspeech download --all
```

Make the animation at the top of this page, or a video of the whole film with `--video`. This needs
[ffmpeg](https://ffmpeg.org).

```bash
uv run ieegspeech animate
```

Run the whole study, or one stage of it. The stages are `settings`, `case`, `cohort`, `anatomy`
and `mapping`.

```bash
uv run ieegspeech run all
```

```bash
uv run ieegspeech run cohort
```

No GPU is needed. Cleaned recordings are cached in `cache/` (about 2 GB). With pip instead of uv,
`pip install -e .` installs the same `ieegspeech` command.

## Use it as a library

```python
from ieegspeech import dataset, models, signals

raw, channels = dataset.load_raw("20")
blocks = dataset.load_blocks("20")
envelopes, times = signals.band_envelopes(signals.preprocess(raw))  # (bands, electrodes, times)

windows, length = signals.make_windows(times, blocks, win=1.0, step=0.25)
X = signals.cut(envelopes, windows["start"].values, length)
y, block = windows["label"].values, windows["block"].values

folds = signals.block_folds(blocks)  # whole blocks are held out
p, _ = models.cross_validate(X, y, block, folds, "logreg")
print(models.scores(y, p))
```

This prints a balanced accuracy of 0.865 and an AUC of 0.929 for sub-20. Replace `"logreg"` with
`"cnn"` or `"lstm"` for the networks.

## Layout

```text
src/ieegspeech/
  dataset.py           downloads the recordings, checks their hashes and loads them
  manifest.csv         every file of the study with its size and hash
  signals.py           cleaning, band envelopes, windows and block-wise folds
  models.py            the three decoders, cross-validation, scores and chance levels
  anatomy.py           matches MRI scans to the template brain and names brain areas
  encoding.py          models that predict brain activity from the speech
  study.py             all settings of the study, and its files
  experiments/
    settings.py        size and learning rate of the networks
    case.py            one patient in detail
    cohort.py          all 46 patients
    pauses.py          speech against pauses
    anatomy.py         brain area of every electrode
    mapping.py         response to sound and preference for speech
  plots.py             draws every figure from the saved results
  animation.py         brain activity of all patients during the film, as a GIF or a video
  summary.py           statistics over patients, and results/summary.md
  cli.py               the ieegspeech command
tests/                 unit tests and one run of the whole study on made-up recordings
results/               tables, small arrays for the figures, figures, animation and summary.md
docs/report.md         the full write-up
```

## Reproducibility

- Every model and every shuffle is seeded. A result does not depend on the number of worker
  processes.
- All numbers in this README and in the report come from the files in [results](results).
  [results/summary.md](results/summary.md) and every figure are generated from them.
- `uv.lock` pins the versions used for the reported numbers.

## What the tests check

- Windows never cross a block border, and no block is used for training and testing at once.
- The relabeling test covers every labeling once, and shifted labels keep their rhythm.
- The decoders find a signal planted in some electrodes and give those electrodes the credit.
- The encoding model finds a delayed response to speech, and finds nothing once the inputs are
  shifted in time.
- A patient whose electrode positions lie off the brain gets no brain areas.
- The download joins its parts, goes on after an interruption and refuses a file with the wrong
  hash.
- Statistics over patients and the animation count each patient once.
- The whole study runs end to end on made-up recordings, gives the same result for any number of
  workers, and the figures can be redrawn from the saved tables.


## References

1. J. Berezutskaya, M. J. Vansteensel, E. J. Aarnoutse, Z. V. Freudenburg, G. Piantoni,
   M. P. Branco and N. F. Ramsey. Open multimodal iEEG-fMRI dataset from naturalistic stimulation
   with a short audiovisual film. Scientific Data 9, 91, 2022.
   [doi:10.1038/s41597-022-01173-0](https://doi.org/10.1038/s41597-022-01173-0)
2. G. Varoquaux. Cross-validation failure. Small sample sizes lead to large error bars. NeuroImage
   180, 68–77, 2018.
   [doi:10.1016/j.neuroimage.2017.06.061](https://doi.org/10.1016/j.neuroimage.2017.06.061)
3. Y. Li and others. Dissecting neural computations in the human auditory pathway using deep neural
   networks for speech. Nature Neuroscience 26(12), 2213–2225, 2023.
   [doi:10.1038/s41593-023-01468-4](https://doi.org/10.1038/s41593-023-01468-4)

The full list is in the report.

## License

The code is released under the MIT license, see [LICENSE](LICENSE). The recordings are not part of
this repository. Their authors published them on OpenNeuro under CC0.
