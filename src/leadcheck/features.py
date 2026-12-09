"""Hand-crafted features: correlations between leads plus waveform polarity.

This follows the idea of a lead "correctness measure": correctly placed leads
have a typical correlation pattern (for example, leads I and II usually move
together, and aVR mirrors lead II). An electrode swap breaks that pattern.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .leads import LEADS


def preprocess(ecgs: np.ndarray, fs: float) -> np.ndarray:
    """Remove baseline wander (0.5 Hz high-pass) and high-frequency noise (40 Hz low-pass)."""
    sos_hp = signal.butter(2, 0.5, "highpass", fs=fs, output="sos")
    sos_lp = signal.butter(4, min(40.0, 0.45 * fs), "lowpass", fs=fs, output="sos")
    out = signal.sosfiltfilt(sos_hp, ecgs, axis=-1)
    out = signal.sosfiltfilt(sos_lp, out, axis=-1)
    return out.astype(np.float32)


def feature_names() -> list[str]:
    n = len(LEADS)
    corr = [f"corr_{LEADS[i]}_{LEADS[j]}" for i in range(n) for j in range(i + 1, n)]
    pol = [f"polarity_{lead}" for lead in LEADS]
    amp = [f"rel_amplitude_{lead}" for lead in LEADS]
    return corr + pol + amp


def lead_features(ecg: np.ndarray) -> np.ndarray:
    """Features for one ECG of shape (12, T).

    * 66 Pearson correlations between all lead pairs
    * 12 polarity scores: (max - |min|) / (max + |min|), positive for upright complexes
    * 12 relative amplitudes: peak-to-peak of each lead / median over leads
    """
    corr = np.corrcoef(ecg)
    iu = np.triu_indices(len(ecg), k=1)
    corr = np.nan_to_num(corr[iu])

    mx, mn = ecg.max(axis=1), np.abs(ecg.min(axis=1))
    polarity = (mx - mn) / (mx + mn + 1e-8)

    p2p = np.ptp(ecg, axis=1)
    rel_amp = p2p / (np.median(p2p) + 1e-8)
    return np.concatenate([corr, polarity, rel_amp]).astype(np.float32)


def feature_matrix(ecgs: np.ndarray) -> np.ndarray:
    return np.stack([lead_features(e) for e in ecgs])
