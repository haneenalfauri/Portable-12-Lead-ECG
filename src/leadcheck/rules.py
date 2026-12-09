"""A simple rule-based check, as a baseline for the learned models.

Clinicians look for these classic signs of limb-electrode reversal:

* LA-RA swap: lead I is inverted and aVR is upright (normally aVR is negative)
* RA-LL swap: lead II is inverted
* LA-LL swap: hard to see by eye; lead III becomes inverted

The rule returns the first matching error, otherwise "correct". It never
predicts a precordial swap.
"""

from __future__ import annotations

import numpy as np

from .leads import IDX


def _polarity(x: np.ndarray) -> float:
    mx, mn = x.max(), abs(x.min())
    return (mx - mn) / (mx + mn + 1e-8)


def rule_predict(ecg: np.ndarray) -> int:
    p = {lead: _polarity(ecg[i]) for lead, i in IDX.items()}
    if p["I"] < -0.2 and p["aVR"] > 0.2:
        return 1  # LA-RA swap
    if p["II"] < -0.2:
        return 3  # RA-LL swap
    if p["III"] < -0.3 and p["aVL"] < -0.2:
        return 2  # LA-LL swap
    return 0


def rule_predict_many(ecgs: np.ndarray) -> np.ndarray:
    return np.array([rule_predict(e) for e in ecgs])
