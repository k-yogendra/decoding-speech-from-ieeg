# Results

Generated from the saved tables by `ieegspeech figures`.

## All patients

| Decoder | Balanced accuracy | Range | AUC | Blocks correct of 13 | p against the first row |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 76.9 ± 10.4 % | 51 to 92 % | 0.826 | 11.9 |  |
| CNN | 75.1 ± 10.9 % | 47 to 91 % | 0.814 | 11.8 | < 0.0001 |
| LSTM | 73.2 ± 10.9 % | 46 to 92 % | 0.782 | 11.5 | < 0.0001 |
| Logistic regression, random windows | 96.1 ± 3.5 % | 87 to 100 % | 0.989 |  | < 0.0001 |

The logistic regression beats chance in 45 of 46 patients (exact block relabeling, false discovery rate 5 %). Averaged over patients the true labels score 76.9 % and the best of the other 1,715 relabelings 68.3 % (p = 0.0006).

## Speech against pauses in all patients

A decoder trained inside speech blocks only separates speech from pauses with an average AUC of 0.765 (median 0.785), against 0.496 with shifted labels (p < 0.0001). It is significant in 43 of 46 patients (false discovery rate 5 %).

## Areas of the brain

| Area | Patients | AUC of one electrode | Speech against music (t) | Timing model (r) |
|---|---:|---:|---:|---:|
| STG | 34 | 0.687* | +3.35* | 0.102* |
| supramarginal | 26 | 0.540* | +0.82* | 0.025* |
| middle and inferior temporal | 34 | 0.549* | +0.65* | 0.021* |
| temporal pole | 22 | 0.556* | +1.02* | 0.012* |
| motor and sensory strip | 36 | 0.540* | +1.09* | 0.029* |
| frontal | 35 | 0.525* | +0.38* | 0.017* |
| parietal | 22 | 0.509 | -0.49* | 0.011* |
| occipital | 15 | 0.528 | -0.84* | 0.016* |

Each patient with at least 3 electrodes in an area counts once. A star marks p < 0.05 over patients after correction over areas.

A patient's AUC goes with the number of electrodes on the STG and supramarginal gyrus (Spearman 0.44, p 0.0029) and with the number of all electrodes (0.31, p 0.04), 44 patients.

## Case study, sub-20

| Decoder | Balanced accuracy | AUC | Blocks correct of 13 |
|---|---:|---:|---:|
| Logistic regression | 86.5 % | 0.929 | 13 |
| CNN | 85.8 ± 0.3 % | 0.926 ± 0.005 | 13 |
| LSTM | 84.4 ± 0.5 % | 0.907 ± 0.005 | 13 |

Exact block relabeling, p = 0.0006 (1,716 relabelings).

## Case study, what matters

| Test set | Whole blocks | Random windows |
|---|---:|---:|
| Logistic regression | 86.5 % | 98.3 % |
| CNN | 86.3 % | 99.4 % |

| Window | Logistic regression | CNN |
|---|---:|---:|
| 0.25 s | 80.5 % | 78.7 % |
| 0.5 s | 83.3 % | 81.4 % |
| 1 s | 86.5 % | 86.3 % |
| 2 s | 89.1 % | 90.5 % |
| 4 s | 92.4 % | 94.2 % |

| Bands | Balanced accuracy |
|---|---:|
| delta | 77.0 % |
| theta | 84.6 % |
| alpha | 78.2 % |
| beta | 75.2 % |
| high frequencies | 81.2 % |
| all but high frequencies | 83.9 % |
| all | 86.5 % |

| Region | Electrodes | Balanced accuracy | Median of random sets of 8 |
|---|---:|---:|---:|
| all | 88 | 86.5 % |  |
| temporal | 42 | 86.5 % | 82.3 % |
| parietal | 30 | 69.4 % | 62.9 % |
| frontal | 8 | 63.5 % |  |
| occipital | 8 | 71.5 % |  |

| Region hidden from the trained CNN | Drop in AUC |
|---|---:|
| temporal | +0.248 |
| parietal | -0.011 |
| frontal | -0.002 |
| occipital | +0.000 |

The best single electrode is T22 with an AUC of 0.939.

## Case study, speech and pauses

| Words in the window | Logistic regression | CNN | LSTM |
|---|---:|---:|---:|
| pause | 0.53 | 0.58 | 0.54 |
| up to 1/3 | 0.68 | 0.72 | 0.70 |
| 1/3 to 2/3 | 0.75 | 0.78 | 0.73 |
| over 2/3 | 0.88 | 0.87 | 0.85 |
| music | 0.22 | 0.23 | 0.24 |

| Speech against pauses | AUC | 95 % of shifted labels | p |
|---|---:|---:|---:|
| all | 0.845 | 0.600 | 0.005 |
| temporal | 0.858 | 0.596 | 0.005 |
| occipital | 0.540 | 0.569 | 0.159 |

## Case study, sound and speech

| Area | Electrodes | Music above rest | Speech above music | Follow speech timing |
|---|---:|---:|---:|---:|
| STG | 10 | 3 | 8 | 3 |
| supramarginal | 11 | 11 | 10 | 9 |
| middle and inferior temporal | 11 | 7 | 6 | 1 |
| temporal pole | 5 | 5 | 1 | 0 |
| motor and sensory strip | 10 | 1 | 6 | 2 |
| frontal | 14 | 4 | 0 | 0 |
| parietal | 17 | 14 | 6 | 3 |
| occipital | 10 | 10 | 1 | 0 |

Phonetic features add to the timing model in 2 of the 18 electrodes that follow speech timing: T14 (+0.021), T12 (+0.002). Over all electrodes 0 pass the correction.

## Every patient

| Patient | Electrodes | Linear | AUC | Blocks correct | p | CNN | LSTM | Linear, random split | Speech against pause, AUC | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sub-55 | 94 | 92.5 % | 0.971 | 13 | 0.0006 | 91.5 % | 91.9 % | 99.6 % | 0.951 | 0.0050 |
| sub-36 | 72 | 90.7 % | 0.965 | 13 | 0.0006 | 89.2 % | 87.2 % | 98.8 % | 0.879 | 0.0050 |
| sub-46 | 59 | 88.7 % | 0.953 | 13 | 0.0006 | 89.8 % | 88.1 % | 98.3 % | 0.944 | 0.0050 |
| sub-43 | 116 | 89.9 % | 0.947 | 13 | 0.0006 | 88.9 % | 85.8 % | 99.6 % | 0.941 | 0.0050 |
| sub-28 | 77 | 89.2 % | 0.946 | 13 | 0.0006 | 89.4 % | 84.0 % | 99.4 % | 0.789 | 0.0050 |
| sub-20 | 88 | 86.5 % | 0.929 | 13 | 0.0006 | 86.3 % | 84.6 % | 98.3 % | 0.845 | 0.0050 |
| sub-05 | 73 | 88.4 % | 0.926 | 13 | 0.0006 | 87.2 % | 84.1 % | 98.9 % | 0.917 | 0.0050 |
| sub-60 | 107 | 85.9 % | 0.922 | 13 | 0.0006 | 84.1 % | 82.5 % | 99.0 % | 0.888 | 0.0050 |
| sub-14 | 109 | 83.4 % | 0.918 | 12 | 0.0006 | 83.7 % | 82.4 % | 99.1 % | 0.854 | 0.0050 |
| sub-19 | 78 | 84.6 % | 0.913 | 13 | 0.0006 | 82.1 % | 80.7 % | 98.4 % | 0.859 | 0.0050 |
| sub-06 | 102 | 82.4 % | 0.910 | 13 | 0.0006 | 82.1 % | 76.4 % | 98.9 % | 0.820 | 0.0050 |
| sub-48 | 83 | 85.5 % | 0.906 | 12 | 0.0006 | 85.4 % | 84.1 % | 98.4 % | 0.766 | 0.0050 |
| sub-17 | 89 | 82.8 % | 0.905 | 12 | 0.0006 | 81.9 % | 77.1 % | 98.6 % | 0.814 | 0.0050 |
| sub-61 | 58 | 83.9 % | 0.905 | 13 | 0.0006 | 83.1 % | 80.6 % | 96.7 % | 0.888 | 0.0050 |
| sub-22 | 45 | 85.3 % | 0.905 | 13 | 0.0006 | 84.6 % | 84.2 % | 95.8 % | 0.834 | 0.0050 |
| sub-59 | 52 | 82.4 % | 0.898 | 13 | 0.0006 | 81.7 % | 81.0 % | 97.5 % | 0.886 | 0.0050 |
| sub-45 | 77 | 81.7 % | 0.891 | 13 | 0.0006 | 80.1 % | 77.1 % | 97.5 % | 0.715 | 0.0050 |
| sub-26 | 81 | 80.5 % | 0.888 | 13 | 0.0006 | 77.3 % | 74.6 % | 99.1 % | 0.922 | 0.0050 |
| sub-34 | 95 | 81.2 % | 0.884 | 13 | 0.0012 | 81.2 % | 79.9 % | 98.8 % | 0.829 | 0.0050 |
| sub-03 | 95 | 81.5 % | 0.880 | 13 | 0.0006 | 81.6 % | 79.1 % | 98.5 % | 0.924 | 0.0050 |
| sub-18 | 61 | 82.5 % | 0.880 | 13 | 0.0006 | 81.3 % | 81.4 % | 97.6 % | 0.806 | 0.0050 |
| sub-12 | 64 | 81.2 % | 0.873 | 13 | 0.0006 | 79.1 % | 78.7 % | 96.1 % | 0.881 | 0.0050 |
| sub-10 | 74 | 80.9 % | 0.871 | 12 | 0.0006 | 78.5 % | 77.9 % | 98.2 % | 0.768 | 0.0050 |
| sub-58 | 104 | 80.4 % | 0.869 | 11 | 0.0006 | 77.4 % | 74.8 % | 98.9 % | 0.786 | 0.0050 |
| sub-49 | 107 | 77.7 % | 0.840 | 13 | 0.0006 | 74.7 % | 75.4 % | 98.2 % | 0.663 | 0.0050 |
| sub-13 | 94 | 76.7 % | 0.838 | 12 | 0.0006 | 76.1 % | 73.8 % | 97.7 % | 0.699 | 0.0050 |
| sub-31 | 96 | 75.6 % | 0.834 | 13 | 0.0006 | 70.9 % | 62.7 % | 98.1 % | 0.651 | 0.0050 |
| sub-27 | 91 | 76.5 % | 0.833 | 11 | 0.0006 | 76.3 % | 69.8 % | 97.3 % | 0.869 | 0.0050 |
| sub-57 | 61 | 77.8 % | 0.832 | 13 | 0.0006 | 74.6 % | 75.8 % | 95.4 % | 0.783 | 0.0050 |
| sub-51 | 69 | 75.7 % | 0.823 | 13 | 0.0006 | 73.5 % | 70.2 % | 95.6 % | 0.634 | 0.0050 |
| sub-41 | 79 | 77.5 % | 0.817 | 12 | 0.0006 | 71.6 % | 71.6 % | 96.9 % | 0.682 | 0.0050 |
| sub-50 | 65 | 73.7 % | 0.809 | 13 | 0.0006 | 67.8 % | 70.4 % | 94.6 % | 0.670 | 0.0050 |
| sub-33 | 60 | 73.1 % | 0.807 | 12 | 0.0006 | 69.6 % | 70.3 % | 94.7 % | 0.754 | 0.0050 |
| sub-39 | 64 | 73.3 % | 0.802 | 12 | 0.0006 | 70.0 % | 70.8 % | 95.5 % | 0.767 | 0.0050 |
| sub-54 | 64 | 72.1 % | 0.771 | 11 | 0.0006 | 66.0 % | 62.3 % | 95.9 % | 0.849 | 0.0050 |
| sub-16 | 103 | 71.1 % | 0.763 | 12 | 0.0006 | 66.3 % | 63.4 % | 97.5 % | 0.705 | 0.0050 |
| sub-25 | 48 | 68.4 % | 0.739 | 10 | 0.0012 | 65.5 % | 60.8 % | 90.3 % | 0.615 | 0.04 |
| sub-63 | 64 | 68.4 % | 0.731 | 12 | 0.0006 | 66.8 % | 64.5 % | 92.9 % | 0.486 | 0.46 |
| sub-32 | 43 | 65.4 % | 0.703 | 12 | 0.0006 | 61.4 % | 57.4 % | 87.5 % | 0.406 | 0.95 |
| sub-02 | 47 | 62.2 % | 0.681 | 10 | 0.0029 | 65.5 % | 67.1 % | 87.1 % | 0.605 | 0.02 |
| sub-24 | 71 | 60.3 % | 0.655 | 11 | 0.0006 | 56.7 % | 54.9 % | 90.9 % | 0.600 | 0.04 |
| sub-07 | 55 | 60.8 % | 0.648 | 7 | 0.01 | 60.3 % | 59.2 % | 89.0 % | 0.719 | 0.0050 |
| sub-30 | 56 | 57.8 % | 0.630 | 10 | 0.0064 | 56.4 % | 53.8 % | 87.7 % | 0.669 | 0.0050 |
| sub-38 | 101 | 52.8 % | 0.544 | 7 | 0.12 | 52.6 % | 45.8 % | 95.4 % | 0.642 | 0.0100 |
| sub-37 | 78 | 57.8 % | 0.536 | 9 | 0.01 | 47.1 % | 56.2 % | 92.5 % | 0.649 | 0.03 |
| sub-40 | 69 | 51.3 % | 0.524 | 8 | 0.05 | 57.5 % | 52.7 % | 89.7 % | 0.557 | 0.17 |
