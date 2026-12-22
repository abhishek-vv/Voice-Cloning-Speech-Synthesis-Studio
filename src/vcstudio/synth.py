"""A tiny source-filter ("Klatt-style") voice synthesiser.

Why this exists
---------------
* ``scripts/make_sample_audio.py`` uses it so Week 1 works with no microphone.
* The test-suite uses it to create audio with a *known* pitch and formants.
* ``MockBackend`` in :mod:`vcstudio.cloner` uses it as an offline stand-in so the
  web UI and pipeline can be developed and tested without a GPU.

It is deliberately simple, and it is NOT a voice-cloning model. It teaches the
physics that real speech models learn:

    glottal pulse train (pitch f0)  ->  vocal-tract resonators (formants)  ->  speech-like sound
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

# Vowel formants (F1, F2, F3) in Hz for an average adult male (Peterson & Barney style).
VOWELS: dict[str, tuple[float, float, float]] = {
    "a": (730, 1090, 2440),
    "e": (530, 1840, 2480),
    "i": (270, 2290, 3010),
    "o": (570, 840, 2410),
    "u": (300, 870, 2240),
}
_BANDWIDTHS = (80.0, 100.0, 140.0)


def _resonator(x: np.ndarray, freq: float, bw: float, sr: int) -> np.ndarray:
    """Second-order digital resonator (one formant), unity gain at DC."""
    r = np.exp(-np.pi * bw / sr)
    theta = 2.0 * np.pi * freq / sr
    a = [1.0, -2.0 * r * np.cos(theta), r * r]
    b = [sum(a)]
    return lfilter(b, a, x)


def _vocal_tract(x: np.ndarray, formants: tuple[float, ...], scale: float, sr: int) -> np.ndarray:
    """Cascade of resonators = a crude vocal tract."""
    y = x
    for f, bw in zip(formants, _BANDWIDTHS):
        y = _resonator(y, min(f * scale, 0.45 * sr), bw, sr)
    return y


def synth_voice(
    duration: float = 6.0,
    sr: int = 22050,
    f0: float = 120.0,
    formant_scale: float = 1.0,
    syllable_rate: float = 3.5,
    vibrato_hz: float = 5.0,
    vibrato_cents: float = 25.0,
    intonation: float = 0.07,
    noise_level: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Create a speech-like waveform with a known pitch and timbre.

    Parameters
    ----------
    f0 : mean fundamental frequency in Hz (~100-130 male, ~200-250 female).
    formant_scale : >1 shifts formants up (shorter vocal tract, "brighter"/female/child).
    syllable_rate : syllables per second (speech is ~3-6).
    noise_level : RMS of added background noise relative to the voice (0 = clean).
    """
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr

    # --- 1. pitch contour: base f0 + slow intonation + vibrato ---------------
    contour = 1.0 + intonation * np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 6.28))
    vib = 2.0 ** ((vibrato_cents / 1200.0) * np.sin(2 * np.pi * vibrato_hz * t))
    inst_f0 = f0 * contour * vib
    phase = 2 * np.pi * np.cumsum(inst_f0) / sr

    # --- 2. glottal source: band-limited sawtooth (rich in harmonics) -----------
    n_harm = int(min(40, (0.45 * sr) // (f0 * 1.3)))
    source = np.zeros(n)
    for k in range(1, max(n_harm, 2) + 1):
        source += np.sin(k * phase) / k
    source += 0.02 * rng.standard_normal(n)  # a touch of breathiness

    # --- 3. syllable envelope with pauses and vowel assignment -------------------
    syl_len = 1.0 / syllable_rate
    n_syl = int(np.ceil(duration / syl_len)) + 1
    order = list(VOWELS)
    rng.shuffle(order)
    mix = np.zeros(n)
    for v_idx, vowel in enumerate(order):
        env = np.zeros(n)
        for s in range(v_idx, n_syl, len(order)):
            start = s * syl_len
            # skip some syllables to create natural pauses
            if (s * 7 + seed) % 11 == 0:
                continue
            mask = (t >= start) & (t < start + syl_len * 0.85)
            local = (t[mask] - start) / (syl_len * 0.85)
            env[mask] = np.sin(np.pi * local) ** 2
        if not env.any():
            continue
        mix += env * _vocal_tract(source, VOWELS[vowel], formant_scale, sr)

    # --- 4. finish ---------------------------------------------------------------
    peak = np.max(np.abs(mix))
    y = 0.8 * mix / peak if peak > 0 else mix
    if noise_level > 0:
        voice_rms = np.sqrt(np.mean(y ** 2))
        y = y + noise_level * voice_rms * rng.standard_normal(n)
        y = y * (0.9 / max(np.max(np.abs(y)), 1e-9))
    return y.astype(np.float32)
