# Decoding speech from intracranial EEG

One decoder in 46 patients who watched the same short film

Yogendra Kumar, December 2026

## Summary

Epilepsy patients with electrodes on the surface of the brain watched a film made of 30 s blocks of
speech and of music. This study trains a decoder for each patient that tells the two apart from 1 s
of brain activity, and tests it only on blocks it has never seen.

- A logistic regression reaches a balanced accuracy of 76.9 ± 10.4 % over 46 patients (mean and
  standard deviation, chance is 50 %). It beats an exact chance level in 45 of them.
- A small CNN and an LSTM do slightly worse, by 1.8 and 3.7 points.
- Testing on random windows instead of unseen blocks would have reported 96.1 %. It gives 95.4 %
  even in a patient whose decoder is at chance in unseen blocks.
- The decoder follows speech and not only the type of block. Trained inside speech blocks alone, it
  tells words from pauses in 43 of 46 patients.
- The superior temporal gyrus carries most of the information. A single electrode there has an
  average AUC of 0.687, against 0.556 or less in every other area.
- One patient was first studied alone. The larger group confirms the main results, and shows that
  this patient's strong response on the supramarginal gyrus is an exception.

## 1. Questions

Patients with epilepsy sometimes have electrodes placed on the surface of the brain for clinical
monitoring. These recordings, called intracranial EEG, are much sharper in time and space than
scalp EEG. Berezutskaya et al. [1] published recordings of 51 such patients who watched the same
short film, made of 30 s blocks of speech and of music.

A decoder that tells speech from music in these data is easy to build and easy to fool. There are
only 13 blocks, two windows cut a fraction of a second apart are almost the same signal, and the
speech and music parts also show different scenes. This study asks four questions.

1. How well can speech be told from music in blocks that the decoder has never seen, and in how
   many of the patients?
2. Do small neural networks beat a linear model on this amount of data?
3. Does the decoder follow the speech itself, or only the type of block?
4. Which parts of the brain carry the information?

## 2. Methods

### 2.1 Data

The recordings are from OpenNeuro dataset ds003688 [1]. The film lasts 6.5 minutes and has 13
blocks of 30 s, 7 with music and 6 with speech, taking turns and starting with music. The film was
in Dutch. The dataset also gives the start and end of every sentence, word, syllable and phoneme.
All 446 words fall inside the speech blocks but fill only 14 to 22 s of each, so a speech block
also contains pauses.

All 46 patients with electrodes on the surface of the brain are included. The other five were
recorded with depth electrodes only. After removing the channels marked as bad, each patient has 43
to 116 electrodes, 3,538 in total. Where the electrodes lie was decided by clinical need and
differs from patient to patient.

One patient, sub-20, is also studied in detail. This patient was chosen before any other was
analysed, because the grids cover temporal, frontal, parietal and occipital cortex of the left
hemisphere. The occipital electrodes are a useful check, since a decoder that reads the picture
instead of the sound would work there.

### 2.2 From recordings to windows

The preprocessing follows the dataset paper and uses MNE [2]. The 50 Hz mains noise and its
multiples are removed and the average of all electrodes is subtracted from each one. The amplitude
over time is taken in five frequency bands (delta 1–4 Hz, theta 5–8 Hz, alpha 8–12 Hz, beta 13–24
Hz and high frequencies 60–120 Hz), put on a log scale and stored at 64 Hz. High-frequency power
reflects the activity of neurons close to the electrode [3].

The decoders see windows of 1 s, taken every 0.25 s. Every window lies inside one block.

### 2.3 Testing on unseen blocks

Six rounds each hold out one music block and the speech block after it, and the last round also
gets the final music block, so every block is tested once. Another pair of blocks is kept for
choosing the penalty of the linear model and for deciding when to stop training the networks.
Inputs are scaled with the training blocks only.

For comparison, the same model is also tested with windows assigned to six rounds at random. This
is a common shortcut, and it puts neighbours of the test windows into the training set.

Scores are given as balanced accuracy, the average of the hit rates for speech and for music, and
as AUC, the chance that a speech window gets a higher output than a music window. Chance is 50 %
and 0.5. A block counts as correct when the average output of its windows is on the right side of
0.5.

### 2.4 Decoders

| Model | Input | Parameters for sub-20 |
|---|---|---:|
| Logistic regression | Average of each band and electrode over the window | 441 |
| CNN | Time course of each band and electrode | 4,721 |
| LSTM | The same time course, read step by step | 22,593 |

The networks are small because the data set is small. They are trained in PyTorch [4] with dropout,
added noise and early stopping. Their size and learning rate were chosen on sub-20 by validation
loss and then used unchanged for every patient. The case study uses five random seeds and the
comparison over patients one. The logistic regression uses scikit-learn [5].

### 2.5 Is it better than chance?

With 13 blocks there are 1,716 ways to call 6 of them speech. The linear model is trained and
tested on all of them in every patient. The p-value is the share of labelings that score at least
as high as the true one. All patients saw the same film, so each labeling can also be scored by its
average over patients, which gives one exact test for the whole group.

Tests that are repeated over patients, electrodes or areas are corrected to a false discovery rate
of 5 %. Comparisons between decoders use the Wilcoxon signed-rank test over patients. The analyses
for all patients were fixed before any of their results were seen.

### 2.6 Speech against pauses

A second decoder is trained inside the speech blocks only. It separates 0.5 s windows that are at
least 80 % filled by words from windows without any word. Both kinds come from the same blocks, so
the type of block cannot help. The score is the AUC inside each held-out block, averaged over
blocks. It is compared with 200 runs in which the labels are shifted in time within each block,
which keeps their rhythm but breaks the link to the recording.

### 2.7 Brain areas

Each patient's MRI scan is matched to a standard template brain (fsaverage) with an affine
transform, using DIPY [7]. The match is made on the whole head first and then refined on the brain
alone. Electrodes take the area of the nearest point of the template's cortex in the
Desikan-Killiany atlas [6]. The quality of the match was judged from the images and never from
decoding scores.

Two patients are left out of this part. sub-30 has no MRI scan. In sub-41 the published electrode
positions lie about 3 cm outside the brain in the patient's own scan. The rule, set before any
score was seen, is that half of a patient's electrodes must lie within 10 mm of the template's
cortex. This leaves 44 patients and 3,403 electrodes, most of them on the left hemisphere.

Three measures are taken for each electrode on its own.

- The AUC of a logistic regression that sees only this electrode.
- A t value that compares its high-frequency power in speech and in music blocks.
- The fit of a timing model inside the speech blocks. This is a ridge regression that predicts
  high-frequency power from the last 0.4 s of speech, described only by when sentences, syllables
  and phonemes happen. The fit is the correlation on held-out blocks.

Electrodes of one patient are not independent, so they are averaged per area first. A patient
counts for an area with at least three electrodes there, and the test is over patients.

### 2.8 Sound against speech in the case study

For sub-20, music blocks are compared with a 3 minute rest recording, which is sound against no
sound, and speech blocks with music blocks, which is speech against another sound. The timing model
is also extended with what kind of sound each phoneme is, for example a stop like p, a hissing
sound like s or a vowel. Both models are compared with 1,000 runs on shuffled inputs. The audio of
the film is not public, so loudness and other acoustic features cannot be used.

## 3. All patients

### 3.1 Decoding in unseen blocks

| Decoder | Balanced accuracy | Lowest and highest | AUC | Blocks correct of 13 |
|---|---:|---:|---:|---:|
| Logistic regression | 76.9 ± 10.4 % | 51 and 92 % | 0.826 | 11.9 |
| CNN | 75.1 ± 10.9 % | 47 and 91 % | 0.814 | 11.8 |
| LSTM | 73.2 ± 10.9 % | 46 and 92 % | 0.782 | 11.5 |

![Decoded probability of speech in every patient over the film](../results/figures/film.png)

Each row is one patient and each column one moment of the film. White marks at the top show when
words are spoken. The blocks are visible in most patients, and the average output also falls in the
longer pauses between sentences.

The logistic regression scores at least 80 % in 24 patients and at least 70 % in 36. Four patients
stay below 60 %. It names all 13 blocks correctly in 24 patients, and 549 of 598 blocks overall.

Both networks score lower than the logistic regression (p < 0.0001 for each). The CNN is ahead in 7
of the 46 patients and the LSTM in 2.

![Scores of every patient with two ways of testing, and networks against the linear model](../results/figures/cohort_scores.png)

### 3.2 Two checks on the score

The first check is the test set. With random windows the same logistic regression scores 96.1 ± 3.5
%, which is 19 points more on average. In sub-38 it gives 95.4 % where unseen blocks give 52.8 %.
There the decoder only recognises the block that a window comes from, and the high score says
nothing about speech.

![Average score of all patients for every way to label the blocks](../results/figures/permutation.png)

The second check is the exact chance level. Averaged over patients, the true labels score 76.9 %
and the best of the 1,715 wrong labelings 68.3 %. This is the lowest p-value the test can give (p =
0.0006). In single patients the true labels pass in 45 of 46.

The wrong labelings score 38 % on average and not 50 %. When a round happens to hold out two blocks
of the same class, that class is rarer in training, and the decoder leans to the wrong side. The
test therefore shows that the labels matter, and not that a score is useful. sub-40 passes with a
balanced accuracy of 51.3 %.

### 3.3 Speech against pauses

![Output of the decoders by share of words, and the speech against pause score of every patient](../results/figures/pauses.png)

The decoder trained inside speech blocks separates words from pauses with an average AUC of 0.765,
against 0.496 with shifted labels. It passes in 43 of 46 patients, and in 21 of them the AUC is
above 0.8. Words and pauses come from the same blocks, so in most patients the recordings follow
the speech itself.

### 3.4 Where the information is

![Single-electrode scores on the template brain, and averages by area](../results/figures/brain_map.png)

| Area | Patients | AUC of one electrode | Speech against music (t) | Timing model (r) |
|---|---:|---:|---:|---:|
| Superior temporal gyrus | 34 | 0.687* | +3.35* | 0.102* |
| Supramarginal | 26 | 0.540* | +0.82* | 0.025* |
| Middle and inferior temporal | 34 | 0.549* | +0.65* | 0.021* |
| Temporal pole | 22 | 0.556* | +1.02* | 0.012* |
| Motor and sensory strip | 36 | 0.540* | +1.09* | 0.029* |
| Frontal | 35 | 0.525* | +0.38* | 0.017* |
| Parietal | 22 | 0.509 | −0.49* | 0.011* |
| Occipital | 15 | 0.528 | −0.84* | 0.016* |

A star marks an area that differs from chance over patients. In all three measures the superior
temporal gyrus (STG) stands far above the rest. Its electrodes prefer speech in 30 of 34 patients,
and they follow the timing of speech in all 34.

Other areas differ from chance by small amounts. Parietal and occipital electrodes are slightly
more active during music, when the scenes are different. The timing model fits a little in every
area. Part of this may come from the preprocessing, because subtracting the average of all
electrodes spreads a strong signal to the others.

The [animation](../results/animation/brain_light.gif) shows the same result over time. It plays the
high-frequency activity of all patients in step on the left side of the template brain. Activity is
given relative to each electrode's own average and spread over the film, and averaged over
neighbouring electrodes (Gaussian weights with a width of 6 mm) with one vote per patient. Places
where only one patient has electrodes stay grey.

Electrode placement explains part of the difference between patients. The AUC of all electrodes
together rises with the number on the STG and supramarginal gyrus (Spearman correlation 0.44, p =
0.003) and less with the number of all electrodes (0.31, p = 0.04). It is not the whole story.
sub-40 scores 51.3 % with 11 STG electrodes, and sub-12 reaches 81.2 % with none.

## 4. One patient in detail

sub-20 has 88 good electrodes over the left temporal, frontal, parietal and occipital cortex. With
the seventh best accuracy of the 46 patients, it shows what a good recording allows and not what a
typical one does.

### 4.1 Three decoders

| Model | Balanced accuracy | AUC | Blocks correct of 13 |
|---|---:|---:|---:|
| Logistic regression | 86.5 % | 0.929 | 13 |
| CNN | 85.8 ± 0.3 % | 0.926 ± 0.005 | 13 |
| LSTM | 84.4 ± 0.5 % | 0.907 ± 0.005 | 13 |

The networks show the mean and standard deviation over five seeds. The gaps between models are
smaller than the gaps between test blocks, where every model scores near 80 % on its worst round
and above 90 % on its best. None of the 1,715 wrong labelings scores as high as the true one (p =
0.0006).

![Training and validation loss of the networks in each of the six rounds](../results/figures/case_training.png)

The training curves show why the networks do not win. Their training loss keeps falling, but the
validation loss stops improving early. They memorise the training blocks.

![Decoded probability of speech over the film for the three decoders](../results/figures/case_film.png)

The three decoders make nearly the same mistakes. Inside speech blocks the output often dips, and
blocks with more speech get higher scores. The first seconds of the film also look like speech to
every model, probably because the start of the film is a sudden event that no training block
contains.

### 4.2 Window length, frequency and place

![Accuracy against window length, for single frequency bands and for single regions](../results/figures/case_sweeps.png)

Regions here are the electrode grids, which are named after the lobe they lie on. Grey dots in the
right panel are 100 random sets of 8 electrodes from the same region.

- Longer windows help. The logistic regression goes from 80.5 % with 0.25 s to 92.4 % with 4 s, and
  the CNN from 78.7 % to 94.2 %. The CNN is ahead only for the longest windows, and this comparison
  was run with one seed.
- Every frequency band works on its own. Theta is the best single band (84.6 %), ahead of
  high-frequency power (81.2 %). Theta activity in auditory cortex follows the rhythm of syllables
  [8], which may be why it changes during speech.
- Temporal electrodes alone do as well as all 88 (both 86.5 %). Random sets of 8 temporal
  electrodes still reach a median of 82.3 %, above the 71.5 % of the 8 occipital ones. Visual
  cortex carries some information, probably because the scenes differ.
- Hiding all temporal electrodes from the trained CNN lowers its AUC by 0.248. Hiding any other
  region changes it by 0.011 or less.
- The best single electrode, on the superior temporal gyrus, reaches an AUC of 0.939 alone. That is
  as good as all electrodes together.

### 4.3 Speech against pauses

With all electrodes the speech against pause decoder reaches an AUC of 0.845. Temporal electrodes
alone reach 0.858 (p = 0.005, the lowest possible with 200 shifted runs), and occipital electrodes
stay at chance (0.540, p = 0.16). The picture cannot explain this, so temporal cortex follows the
speech itself.

### 4.4 Any sound, or only speech?

Li et al. [9] found that primary auditory cortex follows the acoustics of speech, while the STG
follows features that are more specific to speech. No electrode of this patient reaches primary
auditory cortex, which is hidden inside the Sylvian fissure. The closest are those on the
supramarginal gyrus, at the back end of the fissure.

![Response to music, preference for speech, fit of the timing model and gain from phonetic features](../results/figures/mapping.png)

A black edge marks a significant electrode. Faded markers lie on the inner or lower surface.

| Area | Electrodes | Higher for music than rest | Higher for speech than music | Follow speech timing |
|---|---:|---:|---:|---:|
| STG | 10 | 3 | 8 | 3 |
| Supramarginal | 11 | 11 | 10 | 9 |
| Middle and inferior temporal | 11 | 7 | 6 | 1 |
| Temporal pole | 5 | 5 | 1 | 0 |
| Motor and sensory strip | 10 | 1 | 6 | 2 |
| Frontal | 14 | 4 | 0 | 0 |
| Parietal | 17 | 14 | 6 | 3 |
| Occipital | 10 | 10 | 1 | 0 |

- STG electrodes rarely respond to music but most of them prefer speech.
- Supramarginal electrodes respond to both. They also follow the timing of speech best, which looks
  like tracking of the sound itself. This patient is special here. Of the 26 patients with
  electrodes in this area, sub-20 ranks first on all three measures of Section 3.4.
- Occipital electrodes respond to the film but do not prefer speech, which points to the picture.

Knowing what kind of sound each phoneme is adds almost nothing to its timing. Among the 18
electrodes that follow speech timing, two gain a little (+0.021 and +0.002 in correlation), and
none passes when all 88 are tested. Two minutes of speech is probably too little to find such fine
effects.

## 5. Discussion

Speech can be told from music in unseen parts of the film in most patients, although the electrodes
were placed for clinical reasons and each decoder learns from less than 5 minutes of data. The size
of the effect varies a lot, from chance to 92 %, and electrode placement explains some of it.

How the decoder is tested matters far more than which decoder it is. The three models differ by
less than 4 points, and the choice of test set moves the score by 19. Signals from the same block
are so alike that a decoder can do well on random windows by recognising the block. This holds for
any recording with a block design.

The networks do not help here. With 13 blocks they memorise the training data, and averaging each
frequency band over a second seems to keep most of the information. More data per patient, or one
model shared between patients, would be a fairer test for them.

Two results point to speech and not to the scenes. The decoder separates words from pauses inside
the same blocks, and the information sits in the STG, which is known to respond to speech [9].

Comparing one patient with the group was worth the effort. sub-20 alone suggests that the
supramarginal gyrus is as important as the STG. In the other patients it adds little.

## 6. Limitations

- One film. All patients heard the same 13 blocks in the same order, so the results may depend on
  this film. The speech and music blocks also differ in their scenes.
- Few blocks. A score from 13 blocks has a wide error, which is a general problem of small test
  sets [10].
- The decoder tells speech from music or from silence. It does not read out words.
- Loudness is not controlled, because the audio is not public. Part of the preference for speech
  could be a preference for some acoustic feature. Moving lips are not controlled either, but the
  occipital electrodes of sub-20 cannot tell words from pauses.
- The size and learning rate of the networks were chosen on sub-20 only, and the group comparison
  uses one seed. Tuning for each patient could close part of the gap to the linear model, whose
  penalty is chosen for each patient.
- Brain areas come from an affine match to a template. Electrodes sit 3.8 mm from the template's
  cortex on average, so labels near a border between areas can be wrong.
- Coverage is uneven. Most electrodes are on the left hemisphere, and almost none reach primary
  auditory cortex.

## 7. Reproducing

```bash
uv sync
uv run ieegspeech download --all
uv run ieegspeech run all
```

This downloads 5.7 GB from OpenNeuro, runs the five stages and writes the tables, the figures and
`results/summary.md`. Every number in this report is in [results/tables](../results/tables),
[results/arrays](../results/arrays) or [results/summary.md](../results/summary.md). The settings
are in one place, the `Config` class in [study.py](../src/ieegspeech/study.py). The reported
numbers were produced with the package versions pinned in `uv.lock`.

## References

1. Berezutskaya J, Vansteensel MJ, Aarnoutse EJ, Freudenburg ZV, Piantoni G, Branco MP, Ramsey NF
   (2022). Open multimodal iEEG-fMRI dataset from naturalistic stimulation with a short audiovisual
   film. Scientific Data 9, 91.
   [doi:10.1038/s41597-022-01173-0](https://doi.org/10.1038/s41597-022-01173-0)
2. Gramfort A and others (2013). MEG and EEG data analysis with MNE-Python. Frontiers in
   Neuroscience 7, 267. [doi:10.3389/fnins.2013.00267](https://doi.org/10.3389/fnins.2013.00267)
3. Ray S, Maunsell JHR (2011). Different origins of gamma rhythm and high-gamma activity in macaque
   visual cortex. PLoS Biology 9(4), e1000610.
   [doi:10.1371/journal.pbio.1000610](https://doi.org/10.1371/journal.pbio.1000610)
4. Paszke A and others (2019). PyTorch. An imperative style, high-performance deep learning library.
   Advances in Neural Information Processing Systems 32.
5. Pedregosa F and others (2011). Scikit-learn. Machine learning in Python. Journal of Machine
   Learning Research 12, 2825–2830.
6. Desikan RS and others (2006). An automated labeling system for subdividing the human cerebral
   cortex on MRI scans into gyral based regions of interest. NeuroImage 31(3), 968–980.
   [doi:10.1016/j.neuroimage.2006.01.021](https://doi.org/10.1016/j.neuroimage.2006.01.021)
7. Garyfallidis E and others (2014). Dipy, a library for the analysis of diffusion MRI data.
   Frontiers in Neuroinformatics 8, 8.
   [doi:10.3389/fninf.2014.00008](https://doi.org/10.3389/fninf.2014.00008)
8. Giraud A-L, Poeppel D (2012). Cortical oscillations and speech processing. Emerging computational
   principles and operations. Nature Neuroscience 15(4), 511–517.
   [doi:10.1038/nn.3063](https://doi.org/10.1038/nn.3063)
9. Li Y, Anumanchipalli GK, Mohamed A, Chen P, Carney LH, Lu J, Wu J, Chang EF (2023). Dissecting
   neural computations in the human auditory pathway using deep neural networks for speech. Nature
   Neuroscience 26(12), 2213–2225.
   [doi:10.1038/s41593-023-01468-4](https://doi.org/10.1038/s41593-023-01468-4)
10. Varoquaux G (2018). Cross-validation failure. Small sample sizes lead to large error bars.
    NeuroImage 180, 68–77.
    [doi:10.1016/j.neuroimage.2017.06.061](https://doi.org/10.1016/j.neuroimage.2017.06.061)
