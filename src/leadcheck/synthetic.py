"""Synthetic 12-lead ECGs from a simple rotating heart-dipole model.

Used for tests and for trying the pipeline without downloading PTB-XL. The
waveforms are physiologically consistent across leads (all 12 leads are
projections of the same 3-D heart vector), but they are not realistic enough
to draw any clinical conclusion from.
"""

from __future__ import annotations

import numpy as np

# Lead directions: frontal plane angle (degrees, 0 = patient's left, 90 = down)
FRONTAL = {"I": 0, "II": 60, "III": 120, "aVR": -150, "aVL": -30, "aVF": 90}
# Horizontal plane angle for chest leads (0 = patient's left, 90 = anterior)
HORIZONTAL = {"V1": 115, "V2": 95, "V3": 75, "V4": 60, "V5": 30, "V6": 0}


def _wave(t, center, width, amp):
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


def heart_vector(fs: float, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """3-D heart vector (x = left, y = down, z = anterior) over time."""
    t = np.arange(int(fs * seconds)) / fs
    hr = rng.uniform(55, 95)
    rr = 60.0 / hr
    axis = np.deg2rad(rng.normal(50, 25))        # QRS axis in the frontal plane
    elev = np.deg2rad(rng.normal(-20, 10))       # forward/backward tilt
    d_qrs = np.array([np.cos(axis) * np.cos(elev), np.sin(axis) * np.cos(elev), np.sin(elev)])
    d_t = d_qrs + rng.normal(0, 0.2, 3)
    d_p = np.array([np.cos(np.deg2rad(55)), np.sin(np.deg2rad(55)), 0.1])

    v = np.zeros((3, len(t)))
    for beat in np.arange(rng.uniform(0, rr), seconds, rr):
        p = _wave(t, beat, 0.025, 0.15)
        q = _wave(t, beat + 0.16, 0.008, -0.15)
        r = _wave(t, beat + 0.18, 0.010, rng.uniform(1.0, 1.8))
        s = _wave(t, beat + 0.20, 0.010, -0.3)
        tw = _wave(t, beat + 0.42, 0.045, rng.uniform(0.2, 0.4))
        v += np.outer(d_p, p) + np.outer(d_qrs, q + r + s) + np.outer(d_t, tw)
    return v


def project(v: np.ndarray) -> np.ndarray:
    leads = []
    for ang in FRONTAL.values():
        a = np.deg2rad(ang)
        leads.append(np.cos(a) * v[0] + np.sin(a) * v[1])
    for ang in HORIZONTAL.values():
        a = np.deg2rad(ang)
        leads.append(np.cos(a) * v[0] + np.sin(a) * v[2] - 0.3 * v[1])
    return np.stack(leads)


def make_synthetic_ecgs(n: int, fs: float = 100.0, seconds: float = 10.0,
                        noise: float = 0.03, seed: int = 0) -> np.ndarray:
    """Return an array of shape (n, 12, fs * seconds)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ecg = project(heart_vector(fs, seconds, rng))
        ecg += rng.normal(0, noise, ecg.shape)
        ecg += 0.1 * np.sin(2 * np.pi * rng.uniform(0.1, 0.3) * np.arange(ecg.shape[1]) / fs)
        out.append(ecg)
    return np.stack(out).astype(np.float32)
