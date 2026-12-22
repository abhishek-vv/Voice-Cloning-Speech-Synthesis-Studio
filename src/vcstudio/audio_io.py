"""Audio loading, saving, normalising and reference-quality validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from . import config as C


def load_audio(path: str | Path, sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load any audio file as mono float32 in [-1, 1].

    ``sr=None`` keeps the file's native sampling rate; otherwise the audio is
    resampled (librosa uses a high-quality polyphase/soxr resampler).
    """
    y, out_sr = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32), int(out_sr)


def save_wav(path: str | Path, y: np.ndarray, sr: int) -> Path:
    """Write mono 16-bit PCM WAV. Values are clipped to [-1, 1] first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
    return path


def peak_normalize(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale so the loudest sample hits ``peak`` (never amplifies silence)."""
    m = float(np.max(np.abs(y))) if y.size else 0.0
    if m < 1e-8:
        return y
    return (y * (peak / m)).astype(np.float32)


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0


def rms_dbfs(y: np.ndarray) -> float:
    return 20.0 * np.log10(max(rms(y), 1e-10))


def trim_silence(y: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Remove leading/trailing silence quieter than ``top_db`` below peak."""
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed if trimmed.size else y


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: Quietest level the SNR estimator will believe (-70 dBFS). Frames below this are
#: digital silence (noise-gated / edited audio), not a real noise floor; without a
#: floor the estimate would explode to absurd values like 180 dB.
SNR_FLOOR_DBFS = -70.0
SNR_CAP_DB = 60.0


def estimate_snr_db(y: np.ndarray, sr: int) -> float:
    """Rough SNR estimate from the frame-energy distribution (0 .. 60 dB).

    Speech has loud frames (voice) and quiet frames (pauses = background
    noise). The ratio between the 90th and 10th percentile frame RMS is a
    cheap, model-free proxy for SNR. It is an *estimate*, not a measurement:
    it is floored at -70 dBFS and capped at 60 dB so noise-gated audio with
    digital-silence gaps cannot produce nonsense values.
    """
    frame = max(int(0.025 * sr), 1)
    hop = max(int(0.010 * sr), 1)
    frames = librosa.util.frame(y, frame_length=frame, hop_length=hop)
    energies = np.sqrt(np.mean(frames ** 2, axis=0))
    hi, lo = np.percentile(energies, 90), np.percentile(energies, 10)
    lo = max(lo, 10 ** (SNR_FLOOR_DBFS / 20.0))
    hi = max(hi, lo)
    return float(min(20.0 * np.log10(hi / lo), SNR_CAP_DB))


@dataclass
class ReferenceReport:
    """Quality report for a reference (voice-sample) clip."""

    duration_s: float
    sample_rate: int
    rms_dbfs: float
    clipping_ratio: float
    est_snr_db: float
    warnings: list[str] = field(default_factory=list)
    ok: bool = True

    def as_markdown(self) -> str:
        status = "✅ Looks good" if not self.warnings else "⚠️ Check the notes below"
        lines = [
            f"**{status}**",
            "",
            f"- Duration: **{self.duration_s:.1f} s** "
            f"(ideal {C.REF_IDEAL_MIN:.0f}–{C.REF_IDEAL_MAX:.0f} s)",
            f"- Sample rate: {self.sample_rate} Hz",
            f"- Loudness: {self.rms_dbfs:.1f} dBFS (RMS)",
            f"- Clipping: {self.clipping_ratio * 100:.2f} % of samples",
            f"- Estimated SNR: {'over 50' if self.est_snr_db > 50 else f'{self.est_snr_db:.0f}'} dB",
        ]
        for w in self.warnings:
            lines.append(f"- ⚠️ {w}")
        return "\n".join(lines)


def validate_reference(y: np.ndarray, sr: int) -> ReferenceReport:
    """Check a reference clip against the rules in :mod:`config`."""
    dur = len(y) / sr if sr else 0.0
    clip_ratio = float(np.mean(np.abs(y) >= 0.999)) if y.size else 0.0
    snr = estimate_snr_db(y, sr) if dur > 0.2 else 0.0
    warnings: list[str] = []
    ok = True

    if dur < C.REF_MIN_SECONDS:
        warnings.append(
            f"Clip is only {dur:.1f} s. Use at least {C.REF_MIN_SECONDS:.0f} s "
            f"(ideally {C.REF_IDEAL_MIN:.0f}–{C.REF_IDEAL_MAX:.0f} s) of continuous speech."
        )
        ok = False
    elif dur > C.REF_MAX_SECONDS:
        warnings.append(
            f"Clip is {dur:.0f} s; it will be trimmed to the first {C.REF_MAX_SECONDS:.0f} s."
        )
    if clip_ratio > C.REF_CLIP_WARN:
        warnings.append(
            "Audio is clipping (too loud / distorted). Re-record further from the microphone."
        )
    if snr < C.REF_MIN_SNR_DB:
        warnings.append(
            f"Estimated SNR is low ({snr:.0f} dB): background noise will leak into the clone. "
            "Enable noise reduction or record somewhere quieter."
        )
    if rms_dbfs(y) < -40:
        warnings.append("Recording is very quiet; it will be normalised, but noise may be amplified.")

    return ReferenceReport(
        duration_s=dur,
        sample_rate=sr,
        rms_dbfs=rms_dbfs(y),
        clipping_ratio=clip_ratio,
        est_snr_db=snr,
        warnings=warnings,
        ok=ok,
    )
