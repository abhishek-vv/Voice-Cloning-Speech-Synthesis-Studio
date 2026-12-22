"""Digital-signal-processing analysis (Week 1 deliverable).

Everything here maps to a concept from the "Sound Waves, FFT & Spectrograms" week:

    waveform            amplitude vs. time
    average spectrum    FFT magnitude vs. frequency (which frequencies are present)
    Mel-spectrogram     STFT -> Mel filter bank -> dB   (how a model "sees" voice)
    pitch contour (f0)  pYIN tracker (how high / low the voice is over time)
    timbre descriptors  spectral centroid, bandwidth, roll-off
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import librosa
import numpy as np

from . import config as C
from .audio_io import peak_normalize, rms_dbfs

# --------------------------------------------------------------------------
# Spectral representations
# --------------------------------------------------------------------------


def compute_stft_mag(y: np.ndarray, cfg: C.AnalysisConfig = C.ANALYSIS) -> np.ndarray:
    """Magnitude of the Short-Time Fourier Transform, shape (1 + n_fft/2, frames).

    The signal is cut into overlapping windows (n_fft samples, ``hop_length``
    apart); each window is multiplied by a Hann window (to avoid edge artefacts)
    and transformed with the FFT.
    """
    return np.abs(librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length, window="hann"))


def compute_mel_db(y: np.ndarray, sr: int, cfg: C.AnalysisConfig = C.ANALYSIS) -> np.ndarray:
    """Mel-spectrogram in decibels, shape (n_mels, frames).

    Steps: STFT power -> project onto ``n_mels`` triangular filters spaced on the
    Mel scale (dense at low frequencies, like human hearing) -> 10*log10.
    The result is referenced to its own maximum, so 0 dB = loudest cell.
    """
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=min(cfg.fmax, sr / 2),
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max, top_db=cfg.top_db)


def compute_average_spectrum(
    y: np.ndarray, sr: int, cfg: C.AnalysisConfig = C.ANALYSIS
) -> tuple[np.ndarray, np.ndarray]:
    """Long-term average magnitude spectrum in dB (frequencies, magnitude_db).

    Averaging the STFT over all frames gives the "spectral fingerprint" of a
    recording: harmonics show up as regularly spaced peaks (multiples of f0),
    and the broad hills between them are the formants (vocal-tract resonances).
    """
    mag = compute_stft_mag(y, cfg)
    avg = np.mean(mag, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
    db = 20.0 * np.log10(np.maximum(avg, 1e-10) / max(avg.max(), 1e-10))
    return freqs, db


def track_pitch(
    y: np.ndarray, sr: int, cfg: C.AnalysisConfig = C.ANALYSIS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fundamental-frequency (pitch) contour using probabilistic YIN.

    Returns ``(times, f0_hz, voiced_flag)``; f0 is NaN where the sound is
    unvoiced (silence, breaths, "s"/"f" consonants).
    """
    fmax = min(cfg.f0_max, 0.45 * sr)
    f0, voiced, _ = librosa.pyin(
        y,
        fmin=cfg.f0_min,
        fmax=fmax,
        sr=sr,
        frame_length=cfg.n_fft,
        hop_length=cfg.hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=cfg.hop_length)
    return times, f0, voiced


# --------------------------------------------------------------------------
# Scalar features
# --------------------------------------------------------------------------


@dataclass
class AudioFeatures:
    duration_s: float
    sample_rate: int
    rms_dbfs: float
    peak: float
    f0_median_hz: float
    f0_mean_hz: float
    f0_min_hz: float
    f0_max_hz: float
    voiced_ratio: float
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_rolloff_hz: float
    zero_crossing_rate: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def extract_features(
    y: np.ndarray, sr: int, cfg: C.AnalysisConfig = C.ANALYSIS, with_pitch: bool = True
) -> AudioFeatures:
    """Compute the descriptive statistics shown in the UI and CLI."""
    if with_pitch:
        _, f0, voiced = track_pitch(y, sr, cfg)
        vf0 = f0[~np.isnan(f0)]
    else:
        vf0, voiced = np.array([]), np.array([])

    def stat(fn, default=float("nan")):
        return float(fn(vf0)) if vf0.size else default

    S = compute_stft_mag(y, cfg)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=cfg.n_fft)
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=cfg.n_fft)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=cfg.n_fft, roll_percent=0.85)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=cfg.n_fft, hop_length=cfg.hop_length)

    # weight spectral stats by frame energy so silence does not dominate
    w = S.sum(axis=0)
    w = w / w.sum() if w.sum() > 0 else None

    def wmean(a):
        a = a.ravel()
        return float(np.average(a, weights=w)) if w is not None else float(a.mean())

    return AudioFeatures(
        duration_s=len(y) / sr,
        sample_rate=sr,
        rms_dbfs=rms_dbfs(y),
        peak=float(np.max(np.abs(y))) if y.size else 0.0,
        f0_median_hz=stat(np.median),
        f0_mean_hz=stat(np.mean),
        f0_min_hz=stat(np.min),
        f0_max_hz=stat(np.max),
        voiced_ratio=float(np.mean(voiced)) if len(voiced) else float("nan"),
        spectral_centroid_hz=wmean(centroid),
        spectral_bandwidth_hz=wmean(bandwidth),
        spectral_rolloff_hz=wmean(rolloff),
        zero_crossing_rate=float(zcr.mean()),
    )


#: (key, label, unit) used to build tables in the CLI and UI.
FEATURE_TABLE = [
    ("duration_s", "Duration", "s"),
    ("sample_rate", "Sample rate", "Hz"),
    ("rms_dbfs", "Loudness (RMS)", "dBFS"),
    ("f0_median_hz", "Pitch, median (f0)", "Hz"),
    ("f0_min_hz", "Pitch, lowest", "Hz"),
    ("f0_max_hz", "Pitch, highest", "Hz"),
    ("voiced_ratio", "Voiced frames", "ratio"),
    ("spectral_centroid_hz", "Brightness (spectral centroid)", "Hz"),
    ("spectral_bandwidth_hz", "Spectral bandwidth", "Hz"),
    ("spectral_rolloff_hz", "Spectral roll-off (85 %)", "Hz"),
    ("zero_crossing_rate", "Zero-crossing rate", "ratio"),
]


def features_rows(*feats: AudioFeatures) -> list[list]:
    """Rows for a table: [label, value_1, value_2, ..., unit]."""
    rows = []
    for key, label, unit in FEATURE_TABLE:
        vals = []
        for f in feats:
            v = getattr(f, key)
            vals.append("n/a" if (isinstance(v, float) and np.isnan(v)) else round(float(v), 3))
        rows.append([label, *vals, unit])
    return rows


def to_common_rate(
    y_a: np.ndarray, sr_a: int, y_b: np.ndarray, sr_b: int, target: int = C.ANALYSIS.sr
) -> tuple[np.ndarray, np.ndarray, int]:
    """Resample two clips to one rate so their spectrograms share axes."""
    if sr_a != target:
        y_a = librosa.resample(y_a, orig_sr=sr_a, target_sr=target)
    if sr_b != target:
        y_b = librosa.resample(y_b, orig_sr=sr_b, target_sr=target)
    return y_a.astype(np.float32), y_b.astype(np.float32), target


def prepare_for_analysis(y: np.ndarray, sr: int, target: int = C.ANALYSIS.sr) -> tuple[np.ndarray, int]:
    """Resample to the analysis rate and peak-normalise (so loudness differences
    do not distort spectrogram comparison)."""
    if sr != target:
        y = librosa.resample(y, orig_sr=sr, target_sr=target)
    return peak_normalize(y.astype(np.float32), 0.95), target
