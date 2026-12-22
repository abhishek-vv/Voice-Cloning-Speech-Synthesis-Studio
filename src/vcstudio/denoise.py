"""Reference-audio preprocessing.

Voice-cloning models copy *everything* in the reference clip: if there is fan
noise, room echo or a hum, the clone will often reproduce it. Cleaning the
reference first gives a cleaner clone.

Pipeline (each step is individually testable):

    load mono -> high-pass 80 Hz -> learn a noise profile from the quietest frames
              -> trim silence -> cap length -> spectral-gating noise reduction
              -> peak-normalise

Design note (measured, see tests): ``noisereduce`` works best when it is given a
noise-only sample ("profile"). Without one, its stationary mode treats the whole
clip (speech included) as noise and can make the audio *worse*, and its adaptive
mode at high strength slightly damages already-clean recordings. So:

* profile available  -> stationary gating using the profile (best; never harmful in our tests)
* no trustworthy profile -> adaptive gating, strength capped at ``ADAPTIVE_MAX_STRENGTH``
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import noisereduce as nr
import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import config as C
from .audio_io import (
    ReferenceReport,
    load_audio,
    peak_normalize,
    save_wav,
    trim_silence,
    validate_reference,
)

ADAPTIVE_MAX_STRENGTH = 0.6

#: If the learned noise profile shows the recording is already at least this clean,
#: noise reduction is skipped. Measured on synthetic voices (6 clips per level):
#: gain from denoising is +3.9 dB at 20 dB SNR, +1.0 dB at 24 dB, about 0 at 25-26 dB
#: and -3.7 dB at 30 dB, i.e. on clean audio it removes more voice than noise.
CLEAN_ENOUGH_SNR_DB = 25.0

#: Without a noise profile we fall back to the percentile SNR proxy. Real noisy
#: recordings measure roughly 10-30 dB with it; 45+ dB means (near-)digital-silence
#: pauses, i.e. a studio-clean or noise-gated clip that does not need denoising.
CLEAN_PROXY_SNR_DB = 45.0


def highpass(y: np.ndarray, sr: int, cutoff_hz: float = 80.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass: removes rumble / handling noise / mains
    hum fundamentals below the lowest human voice (~65 Hz)."""
    sos = butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def estimate_noise_profile(
    y: np.ndarray,
    sr: int,
    quantile: float = 0.2,
    min_seconds: float = 0.3,
    min_gap_db: float = 6.0,
    max_spread: float = 1.6,
) -> np.ndarray | None:
    """Collect a noise-only sample from the quietest 25 ms frames of the clip.

    Room tone is *stationary*: its frame energy hardly changes. Quiet speech
    (word endings, soft consonants) is not. So the quiet frames are accepted as
    a noise profile only if their RMS values are tightly clustered
    (``max/min <= max_spread``). Returns ``None`` ("no trustworthy profile") when:

      * the clip is too short or has under ``min_seconds`` of quiet frames,
      * the quiet frames are digital silence (nothing to learn),
      * their energy is not stationary (probably quiet speech, not room tone), or
      * they are less than ``min_gap_db`` below the loud frames (no real speech/noise contrast).
    """
    frame = max(int(0.025 * sr), 1)
    n = len(y) // frame
    if n < 8:
        return None
    frames = y[: n * frame].reshape(n, frame).astype(np.float64)
    e = np.sqrt(np.mean(frames ** 2, axis=1))
    mask = e <= np.quantile(e, quantile)
    quiet, e_q = frames[mask], e[mask]
    if quiet.shape[0] * frame < min_seconds * sr:
        return None
    quiet_rms = float(np.sqrt(np.mean(quiet ** 2)))
    if quiet_rms < 1e-5 or e_q.min() < 1e-6:
        return None
    if e_q.max() / e_q.min() > max_spread:
        return None
    if 20.0 * np.log10(np.quantile(e, 0.9) / quiet_rms) < min_gap_db:
        return None
    return quiet.reshape(-1).astype(np.float32)


def snr_from_profile(y: np.ndarray, sr: int, profile: np.ndarray) -> float:
    """SNR in dB: loud-frame (90th percentile) RMS of the clip vs RMS of its noise profile."""
    frame = max(int(0.025 * sr), 1)
    n = len(y) // frame
    frames = y[: n * frame].reshape(n, frame).astype(np.float64)
    loud = float(np.quantile(np.sqrt(np.mean(frames ** 2, axis=1)), 0.9))
    noise = float(np.sqrt(np.mean(profile.astype(np.float64) ** 2))) + 1e-12
    return 20.0 * np.log10(max(loud, 1e-12) / noise)


def reduce_noise(
    y: np.ndarray,
    sr: int,
    strength: float = 0.8,
    noise_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Spectral-gating noise reduction using the ``noisereduce`` library.

    How it works: the signal is converted to a spectrogram, a per-frequency noise
    threshold is learned (from ``noise_profile`` when given, otherwise adaptively
    from the clip), and time-frequency cells below the threshold are attenuated
    by ``strength`` (0 = off, 1 = remove fully).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength == 0.0 or y.size == 0:
        return y
    if noise_profile is not None:
        out = nr.reduce_noise(y=y, sr=sr, y_noise=noise_profile, stationary=True, prop_decrease=strength)
    else:
        out = nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=min(strength, ADAPTIVE_MAX_STRENGTH))
    return np.asarray(out, dtype=np.float32)


@dataclass
class PreprocessResult:
    path: Path                 # cleaned reference written to disk
    audio: np.ndarray          # cleaned samples
    sr: int
    report_before: ReferenceReport
    report_after: ReferenceReport
    steps: list[str]
    used_noise_profile: bool = False


def preprocess_reference(
    src: str | Path,
    out_path: str | Path,
    target_sr: int = 22050,
    denoise: bool = True,
    strength: float = 0.8,
    max_seconds: float = C.REF_MAX_SECONDS,
) -> PreprocessResult:
    """Clean a reference clip and write it to ``out_path`` (WAV, mono, 16-bit)."""
    y, sr = load_audio(src, sr=target_sr)
    before = validate_reference(y, sr)
    steps: list[str] = [f"loaded mono @ {sr} Hz"]

    y = highpass(y, sr)
    steps.append("high-pass 80 Hz")

    # learn the noise profile BEFORE trimming: the leading/trailing "room tone" is the best sample
    profile = estimate_noise_profile(y, sr) if denoise else None
    profile_snr = snr_from_profile(y, sr, profile) if profile is not None else None
    if profile_snr is not None:
        skip_clean, clean_snr = profile_snr >= CLEAN_ENOUGH_SNR_DB, profile_snr
    else:
        skip_clean, clean_snr = before.est_snr_db >= CLEAN_PROXY_SNR_DB, before.est_snr_db

    y = trim_silence(y, top_db=35.0)
    steps.append("trimmed leading/trailing silence")

    max_samples = int(max_seconds * sr)
    if len(y) > max_samples:
        y = y[:max_samples]
        steps.append(f"cut to first {max_seconds:.0f} s")

    if denoise and skip_clean:
        steps.append(f"noise reduction skipped: recording is already clean (SNR about {clean_snr:.0f} dB)")
        profile = None
    elif denoise:
        y = reduce_noise(y, sr, strength=strength, noise_profile=profile)
        if profile is not None:
            steps.append(
                f"noise reduction (strength {strength:.2f}, learned from {len(profile) / sr:.1f} s of background noise)"
            )
        else:
            steps.append(
                f"noise reduction (adaptive, strength {min(strength, ADAPTIVE_MAX_STRENGTH):.2f}; "
                "no clean noise sample found in the clip)"
            )

    y = peak_normalize(y, 0.95)
    steps.append("peak-normalised to -0.4 dBFS")

    save_wav(out_path, y, sr)
    after = validate_reference(y, sr)
    return PreprocessResult(Path(out_path), y, sr, before, after, steps, used_noise_profile=profile is not None)
