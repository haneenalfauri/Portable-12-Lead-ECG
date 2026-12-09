"""Lead definitions and simulation of electrode placement errors.

A 12-lead ECG is recorded from 10 electrodes. The six limb leads are
differences between the right-arm (RA), left-arm (LA) and left-leg (LL)
electrodes:

    I   = LA - RA          aVR = RA - (LA + LL) / 2
    II  = LL - RA          aVL = LA - (RA + LL) / 2
    III = LL - LA          aVF = LL - (RA + LA) / 2

Swapping two limb electrodes therefore permutes and/or inverts limb leads
in a fixed way, which lets us create realistic misplacement examples from
correctly recorded ECGs. The precordial leads (V1-V6) are measured against
the average of the three limb electrodes, which does not change when the
limb electrodes are swapped.
"""

from __future__ import annotations

import numpy as np

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
IDX = {name: i for i, name in enumerate(LEADS)}

CLASSES = ("correct", "LA-RA swap", "LA-LL swap", "RA-LL swap", "precordial swap")


def _limb(ecg: np.ndarray, mapping: dict[str, tuple[str, int]]) -> np.ndarray:
    """Return a copy where each limb lead is replaced by sign * another lead."""
    out = ecg.copy()
    for target, (source, sign) in mapping.items():
        out[IDX[target]] = sign * ecg[IDX[source]]
    return out


def swap_la_ra(ecg: np.ndarray) -> np.ndarray:
    """Left and right arm electrodes swapped (the most common error)."""
    return _limb(ecg, {"I": ("I", -1), "II": ("III", 1), "III": ("II", 1),
                       "aVR": ("aVL", 1), "aVL": ("aVR", 1)})


def swap_la_ll(ecg: np.ndarray) -> np.ndarray:
    """Left arm and left leg electrodes swapped."""
    return _limb(ecg, {"I": ("II", 1), "II": ("I", 1), "III": ("III", -1),
                       "aVL": ("aVF", 1), "aVF": ("aVL", 1)})


def swap_ra_ll(ecg: np.ndarray) -> np.ndarray:
    """Right arm and left leg electrodes swapped."""
    return _limb(ecg, {"I": ("III", -1), "II": ("II", -1), "III": ("I", -1),
                       "aVR": ("aVF", 1), "aVF": ("aVR", 1)})


def swap_precordial(ecg: np.ndarray, pair: int) -> np.ndarray:
    """Two neighbouring chest electrodes swapped: pair 0 = V1/V2, ..., 4 = V5/V6."""
    out = ecg.copy()
    a, b = IDX["V1"] + pair, IDX["V1"] + pair + 1
    out[[a, b]] = out[[b, a]]
    return out


def apply_error(ecg: np.ndarray, label: int, rng: np.random.Generator) -> np.ndarray:
    """Apply placement error ``label`` (index into ``CLASSES``) to one ECG of shape (12, T)."""
    if label == 0:
        return ecg.copy()
    if label == 1:
        return swap_la_ra(ecg)
    if label == 2:
        return swap_la_ll(ecg)
    if label == 3:
        return swap_ra_ll(ecg)
    if label == 4:
        return swap_precordial(ecg, int(rng.integers(0, 5)))
    raise ValueError(f"unknown label {label}")


def make_examples(
    ecgs: np.ndarray,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Create one example per class from every ECG.

    Each recording appears once in every class, so the classes are balanced
    and the model cannot tell classes apart by which patients they contain.

    Returns arrays of shape (n * n_classes, 12, T), labels, and repeated groups.
    """
    n_classes = len(CLASSES)
    X = np.empty((len(ecgs) * n_classes, *ecgs.shape[1:]), dtype=np.float32)
    y = np.empty(len(ecgs) * n_classes, dtype=np.int64)
    k = 0
    for ecg in ecgs:
        for label in range(n_classes):
            X[k] = apply_error(ecg, label, rng)
            y[k] = label
            k += 1
    g = np.repeat(groups, n_classes) if groups is not None else None
    return X, y, g
