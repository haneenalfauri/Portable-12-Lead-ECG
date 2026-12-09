# Portable-12-Lead-ECG

**A wireless, multi-board portable ECG: radio protocol, signal processing, and machine learning to detect swapped electrodes.**

*Haneen Alfauri, Washington University in St. Louis*

## In plain words

A standard hospital ECG uses 10 electrodes wired to one machine. It gives a full 12-lead picture of the heart, but the wires get in the way, especially during exercise stress tests, and patients cannot wear it at home. Portable ECGs are wireless but usually record only one or a few leads.

This project explores the middle ground: **several small wireless ECG boards on the body that together reconstruct a 12-lead ECG.** That raises three problems:

1. **Synchronisation:** many boards send data over one radio channel. Their packets must not collide, and every sample must stay tied to the right time and lead.
2. **Signal quality:** small boards pick up more noise, so their signals have to be aligned and cleaned before they can be compared with a hospital ECG.
3. **Electrode placement:** if a board is placed in the wrong spot, or two boards are mixed up, the ECG can look like heart disease. The system should notice.

The repository has a part for each problem: radio firmware, a signal-processing pipeline, and a machine-learning model that recognises swapped electrodes.

**Result:** on 807 held-out patients from a public hospital dataset, a 1-D convolutional network recognises whether the electrodes are placed correctly, and which ones are swapped, in **97.5%** of cases. A rule-based check of the kind used by eye gets 38%.

## Contents

- [1. Wireless protocol (firmware)](#1-wireless-protocol-firmware)
- [2. Signal processing](#2-signal-processing)
- [3. Detecting swapped electrodes with machine learning](#3-detecting-swapped-electrodes-with-machine-learning)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)

## 1. Wireless protocol (firmware)

A central controller polls the boards one at a time. It sends a short **permit** packet carrying one board's ID; only that board answers, with its ID and a block of ECG samples. Then the controller moves on to the next board.

<p align="center">
  <img src="docs/figures/protocol.png" alt="Round-robin protocol between controller and ECG boards" width="720">
</p>

- **No collisions:** only the permitted board transmits.
- **Nothing lost:** boards buffer samples between permits.
- **Robust:** a board that does not answer within 30 ms is skipped, so one failed board cannot stall the system.
- **Power saving:** the controller sleeps after repeated failed polls.

Implemented in C for TI CC1350 boards; see [`firmware/`](firmware/).

**How many boards can one controller serve?** The analysis below varies the packet size, sampling rate and buffer size. Larger packets carry more samples per poll but leave time for fewer boards, so the system can be tuned between many boards and high data rates.

<table>
<tr>
<td align="center"><img src="docs/figures/scaling_payload.png" alt="Boards supported vs packet size" width="250"><br><sub>Packet size</sub></td>
<td align="center"><img src="docs/figures/scaling_sampling_rate.png" alt="Boards supported vs sampling rate" width="250"><br><sub>Sampling rate</sub></td>
<td align="center"><img src="docs/figures/scaling_buffer.png" alt="Boards supported vs buffer size" width="250"><br><sub>Buffer size</sub></td>
</tr>
</table>

## 2. Signal processing

[`signal_processing/ecg_preprocessing.py`](signal_processing/ecg_preprocessing.py) compares a board's recording with a reference ECG recorded at the same time:

1. **Baseline removal:** 0.5 Hz high-pass Butterworth filter
2. **Time alignment:** cross-correlation finds and removes the delay between the two recordings
3. **Power-line noise:** Chebyshev band-stop filters at 50 and 60 Hz
4. **Smoothing:** low-pass filtering and a Kalman filter
5. **Waveform analysis:** R-peak detection, P/QRS/T delineation and signal-quality scoring (NeuroKit2)
6. **Evaluation:** RMSE between board and reference after each step

The recordings themselves are not included. The [notebook](notebooks/lead_misplacement_detection.ipynb) applies the same kind of filtering to public ECG data.

**Lead correlations as a placement check.** Leads that look at the heart from similar angles rise and fall together. Lead I and lead II are strongly correlated in healthy ECGs, while lead III relates to them less consistently. A board in the wrong place breaks this pattern, which is the idea behind part 3.

<p align="center">
  <img src="docs/figures/lead_correlation_pearson.png" alt="Correlation between leads I, II and III" width="640">
</p>

<p align="center"><sub>Pearson correlation between leads I, II and III, computed on ECGs of healthy subjects from the CODE-test dataset (Ribeiro et al., 2020; CC BY 4.0).</sub></p>

## 3. Detecting swapped electrodes with machine learning

Swapped electrodes are a well-known source of misleading ECGs in hospitals too, and a portable system with many boards makes mix-ups more likely. The question here is: **can a model tell from the ECG alone whether, and which, electrodes were swapped?**

**Data:** [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/), 21,799 clinical 12-lead ECGs from 18,869 patients (Wagner et al., 2020; CC BY 4.0). Recordings flagged with electrode problems are excluded.

<p align="center">
  <img src="docs/figures/example_swap.png" alt="Limb leads of a PTB-XL ECG with correct placement and with the arm electrodes swapped" width="760">
</p>

<p align="center"><sub>A PTB-XL recording (Wagner et al., 2020; CC BY 4.0), first 4 seconds of the six limb leads.</sub></p>

**Creating swapped examples.** Limb leads are differences between the arm and leg electrodes (for example lead I = left arm − right arm). Swapping two electrodes therefore inverts or exchanges specific leads in an exact, known way. That lets every correct ECG be turned into realistic swapped versions:

| Class | What happened | Effect on the ECG |
|---|---|---|
| correct | – | – |
| LA-RA swap | left and right arm swapped | lead I inverted, II ↔ III, aVR ↔ aVL |
| LA-LL swap | left arm and left leg swapped | I ↔ II, lead III inverted, aVL ↔ aVF |
| RA-LL swap | right arm and left leg swapped | all three limb leads inverted and exchanged |
| precordial swap | two neighbouring chest electrodes swapped | two V leads exchanged |

The exact transformations are in [`src/leadcheck/leads.py`](src/leadcheck/leads.py) and checked against the electrode equations in the tests.

**Models**, from simplest to most flexible:

1. **Rule-based check:** the signs clinicians look for by eye (for example an inverted lead I with an upright aVR).
2. **Gradient boosting on lead-correlation features:** the 66 correlations between all lead pairs, plus the polarity and relative amplitude of each lead (90 features).
3. **1-D convolutional network** on the raw 12-lead waveform.

**Evaluation:** the recommended PTB-XL split (folds 1–8 train, 9 validation, 10 test), with all ECGs of a patient in the same fold. Results are reported per class, as confusion matrices, and by diagnosis, since some heart conditions mimic a swapped electrode.

### Results

8,000 PTB-XL ECGs (6,392 train, 801 validation, 807 test), each turned into one example per class: 4,035 test examples.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Rule-based check | 38.5% | 0.30 |
| Gradient boosting (lead-correlation features) | 93.3% | 0.93 |
| **1-D CNN (raw ECG)** | **97.5%** | **0.97** |

Share of each placement recognised by the CNN: correct 94.4%, LA-RA swap 99.6%, LA-LL swap 98.1%, RA-LL swap 99.9%, chest swap 95.4%.

<p align="center">
  <img src="docs/figures/confusion_matrices.png" alt="Confusion matrices of the three models" width="900">
</p>

**What the results show**

- **Rules by eye miss most swaps.** The classic signs only catch some arm swaps and never the LA-LL or chest swaps, which barely change how individual leads look.
- **Relationships between leads carry the signal.** Gradient boosting on lead correlations alone reaches 93%. A CNN that sees all 12 waveforms together does better (97.5%), especially on the LA-LL swap, the hardest one to spot (87% → 98%).
- **The remaining errors are subtle cases:** a correct ECG mistaken for a chest swap, or the reverse (about 4–5% each). Neighbouring chest leads look alike, so swapping them changes little.
- **Abnormal hearts are slightly harder.** Accuracy is 99.0% on normal ECGs and 95–97% on ECGs with infarction, ST/T changes, conduction disturbances or hypertrophy, conditions that can themselves mimic a misplaced electrode.

<table>
<tr>
<td align="center"><img src="docs/figures/accuracy_by_diagnosis.png" alt="CNN accuracy by diagnosis" width="420"></td>
<td align="center"><img src="docs/figures/feature_importance.png" alt="Most important lead-correlation features" width="380"></td>
</tr>
<tr>
<td align="center"><sub>CNN accuracy by diagnosis</sub></td>
<td align="center"><sub>Features the gradient-boosting model relies on most: correlations between neighbouring chest leads (for chest swaps) and between limb and chest leads (for limb swaps)</sub></td>
</tr>
</table>

**Limitations.** Swapped examples are simulated from correct recordings. Real misplacements are not always clean swaps (an electrode can be a few centimetres off), so accuracy on real-world errors will be lower. Testing on recordings with documented placement errors would be the next step.

Reproduce with [`notebooks/lead_misplacement_detection.ipynb`](notebooks/lead_misplacement_detection.ipynb) on Google Colab (GPU runtime, about 20 minutes).

## Repository structure

```
Portable-12-Lead-ECG/
├── firmware/                 # C firmware for controller and ECG boards (TI CC1350)
├── signal_processing/        # filtering, alignment and comparison of board vs reference ECG
├── src/leadcheck/            # electrode-swap simulation, features, models, PTB-XL loader
├── notebooks/
│   └── lead_misplacement_detection.ipynb
├── tests/
└── docs/figures/
```

## Getting started

```bash
git clone https://github.com/haneenalfauri/Portable-12-Lead-ECG.git
cd Portable-12-Lead-ECG
pip install -e ".[data,cnn,dev]"
pytest
```

The tests use simulated ECGs, so they run without downloading any data.

## References

**Data**

- Wagner P., Strodthoff N., Bousseljot R., Samek W., Schaeffter T. (2022). PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). *PhysioNet*. RRID:SCR_007345. https://doi.org/10.13026/kfzx-aw45
- Wagner P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7:154. https://doi.org/10.1038/s41597-020-0495-6
- Pollard T. et al. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z

- Ribeiro A.H. et al. (2020). Automatic diagnosis of the 12-lead ECG using a deep neural network. *Nature Communications* 11:1760. https://doi.org/10.1038/s41467-020-15432-4
- Ribeiro A.H. et al. (2020). CODE-test: an annotated 12-lead ECG dataset. *Zenodo*. https://doi.org/10.5281/zenodo.3765780

PTB-XL and CODE-test are released under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/). The ECG shown in the swap figure is a PTB-XL recording; the lead-correlation figure uses CODE-test. Neither dataset is included in this repository.

**Methods and tools**

- Makowski D. et al. (2021). NeuroKit2: a Python toolbox for neurophysiological signal processing. *Behavior Research Methods* 53:1689–1696. https://doi.org/10.3758/s13428-020-01516-y
- Puurtinen M., Viik J., Hyttinen J. (2009). Best electrode locations for a small bipolar ECG device: signal strength analysis of clinical data. *Annals of Biomedical Engineering* 37(2):331–336.

## License

MIT for the code in this repository. Files in `firmware/` are based on Texas Instruments examples and keep TI's BSD license notice.
