"""Three-layer disclosure / provenance system for generated audio.

Layer 1: audible chime       a short two-tone "AI voice" jingle at the start and end.
                             Obvious to any listener; trivially removable by editing.
Layer 2: WAV metadata        title / comment / software / date tags (RIFF LIST-INFO)
                             + a sidecar ``.provenance.json`` with the file's SHA-256.
                             Machine-readable; lost if the file is re-encoded.
Layer 3: spread-spectrum     a faint, key-dependent high-frequency noise pattern added
         watermark           under the speech; detectable by correlation if you hold the
                             key. In our tests (synthetic voice) it survived gain changes,
                             added noise, 16-bit quantisation, an MP3 round trip and a
                             24k->16k->24k resample, but NOT trimming / time-shifting
                             (the detector needs the original alignment), nor a determined
                             attacker. See ETHICS.md for the measured table.

None of these is tamper-proof. Together they make honest use easy, accidental
misuse unlikely, and deliberate misuse require effort. See ETHICS.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from . import config as C

# ==========================================================================
# Layer 1: audible chime
# ==========================================================================


def make_chime(sr: int, tone_seconds: float = 0.22, gap_seconds: float = 0.04, level: float = 0.22) -> np.ndarray:
    """Two descending tones (A5 -> E5) with fades: the 'AI voice' signature."""
    def tone(freq: float) -> np.ndarray:
        n = int(tone_seconds * sr)
        t = np.arange(n) / sr
        env = np.sin(np.pi * np.linspace(0, 1, n)) ** 0.6  # soft attack/release, no clicks
        return level * env * (np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t)) / 1.25

    gap = np.zeros(int(gap_seconds * sr))
    return np.concatenate([tone(880.0), gap, tone(659.25)]).astype(np.float32)


def add_audible_chime(y: np.ndarray, sr: int, position: str = "both") -> np.ndarray:
    """Add the chime at the 'start', 'end' or 'both' ends of the audio, with 250 ms padding."""
    chime = make_chime(sr)
    pad = np.zeros(int(0.25 * sr), dtype=np.float32)
    parts = []
    if position in ("start", "both"):
        parts += [chime, pad]
    parts.append(y.astype(np.float32))
    if position in ("end", "both"):
        parts += [pad, chime]
    return np.concatenate(parts)


# ==========================================================================
# Layer 3: spread-spectrum watermark
# ==========================================================================

#: The watermark lives above this frequency. Speech carries most of its energy
#: below ~3 kHz, so correlating only the upper band removes most of the
#: interference from the speech itself and makes detection about 8x stronger.
WM_BAND_HZ = 2000.0

#: z-score decision threshold. Measured on unmarked audio / wrong keys the
#: statistic behaves like N(0, ~1) (max |z| about 3 in ~100 trials), so 6 gives a
#: false-positive probability around 1e-9.
DETECTION_THRESHOLD = 6.0


def _key_to_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


def _pn_sequence(n: int, key: str) -> np.ndarray:
    """Key-dependent pseudo-random +/-1 sequence."""
    rng = np.random.default_rng(_key_to_seed(key))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n)


def _envelope(y: np.ndarray, sr: int) -> np.ndarray:
    """Smoothed loudness envelope (50 ms) with a floor, used to hide the watermark
    under the speech instead of adding audible hiss in the pauses."""
    win = max(int(0.05 * sr), 1)
    env = uniform_filter1d(np.abs(y.astype(np.float64)), size=win, mode="nearest")
    floor = 0.1 * float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
    return np.maximum(env, floor)


def _highpass(x: np.ndarray, sr: int, cutoff: float = WM_BAND_HZ) -> np.ndarray:
    cutoff = min(cutoff, 0.45 * sr)
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def _pattern(y: np.ndarray, sr: int, key: str) -> np.ndarray:
    """The watermark waveform: high-passed (envelope x key-seeded noise)."""
    return _highpass(_envelope(y, sr) * _pn_sequence(len(y), key), sr)


def embed_spread_spectrum(y: np.ndarray, sr: int, key: str, strength: float = 0.02) -> np.ndarray:
    """Add ``strength * highpass(envelope * PN(key))`` to the signal.

    ``strength`` is relative to the local loudness; 0.02 corresponds to roughly
    -37 dB below the speech, a faint high-frequency texture that is not
    noticeable in normal listening. Raising it makes detection more robust and
    the mark more audible.
    """
    y = y.astype(np.float64)
    return (y + strength * _pattern(y, sr, key)).astype(np.float32)


@dataclass
class DetectionResult:
    z_score: float
    detected: bool
    n_samples: int

    def as_markdown(self) -> str:
        verdict = "✅ **Watermark detected**" if self.detected else "❌ No watermark found for this key"
        return f"{verdict} (z-score {self.z_score:.1f}; threshold {DETECTION_THRESHOLD:.0f}; {self.n_samples} samples)"


def detect_spread_spectrum(y: np.ndarray, sr: int, key: str, threshold: float = DETECTION_THRESHOLD) -> DetectionResult:
    """Correlation detector.

    Statistic: z = sum(x_hp * w) / sqrt(sum((x_hp * w)^2)), where x_hp is the
    audio high-passed at ``WM_BAND_HZ`` and w is the key's watermark pattern.
    With no watermark each term has a random sign, so z behaves like N(0, ~1).
    With the watermark present the terms share a positive bias and z grows like
    strength * sqrt(N). The audio must have the same length/alignment as when the
    mark was embedded (i.e. not trimmed or resampled).
    """
    x = y.astype(np.float64)
    w = _pattern(x, sr, key)
    prod = _highpass(x, sr) * w
    denom = float(np.sqrt(np.sum(prod ** 2)))
    z = float(np.sum(prod) / denom) if denom > 0 else 0.0
    return DetectionResult(z_score=z, detected=z > threshold, n_samples=len(x))


# ==========================================================================
# Key management
# ==========================================================================


def get_watermark_key(state_dir: str | Path = C.STATE_DIR) -> str:
    """Return the secret watermark key.

    Priority: ``VCSTUDIO_WATERMARK_KEY`` env var, else a random key generated on
    first use and stored in ``.vcstudio/watermark.key`` (git-ignored, mode 600).
    Anyone holding the key can verify audio from this studio.
    """
    env = os.environ.get("VCSTUDIO_WATERMARK_KEY")
    if env:
        return env
    state_dir = Path(state_dir)
    key_file = state_dir / "watermark.key"
    if key_file.exists():
        return key_file.read_text().strip()
    state_dir.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(16)
    key_file.write_text(key)
    try:
        key_file.chmod(0o600)
    except OSError:
        pass
    return key


def key_fingerprint(key: str) -> str:
    """Short public identifier of a key (safe to store in provenance files)."""
    return hashlib.sha256(("fp:" + key).encode()).hexdigest()[:12]


# ==========================================================================
# Layer 2: metadata + provenance sidecar
# ==========================================================================


def write_wav_with_metadata(path: str | Path, y: np.ndarray, sr: int, tags: dict[str, str]) -> Path:
    """Write a 16-bit mono WAV with RIFF LIST-INFO tags (via libsndfile).

    Supported tag names: title, comment, software, date, artist, copyright, license.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(str(path), "w", samplerate=sr, channels=1, subtype="PCM_16", format="WAV") as f:
        for name, value in tags.items():
            setattr(f, name, value)
        f.write(np.clip(y, -1.0, 1.0))
    return path


def read_wav_metadata(path: str | Path) -> dict[str, str]:
    """Read the tags written by :func:`write_wav_with_metadata`."""
    out: dict[str, str] = {}
    with sf.SoundFile(str(path)) as f:
        for name in ("title", "comment", "software", "date", "artist", "copyright", "license"):
            try:
                v = getattr(f, name)
            except Exception:
                v = None
            if v:
                out[name] = v
    return out


AI_TAG_TITLE = "AI-generated synthetic voice"


def build_tags(provenance: dict) -> dict[str, str]:
    comment = (
        f"AI-GENERATED AUDIO. Synthetic speech created with {provenance['model']}; "
        f"consent_id={provenance['consent_id']}; generated={provenance['generated_utc']}; "
        "not a recording of a real person speaking."
    )
    return {
        "title": AI_TAG_TITLE,
        "comment": comment,
        "software": C.GENERATOR_NAME,
        "date": provenance["generated_utc"][:10],
    }


def write_provenance_sidecar(wav_path: str | Path, provenance: dict) -> Path:
    """Write ``<name>.provenance.json`` containing the WAV's SHA-256 so later
    edits to the audio can be detected."""
    from .audio_io import sha256_file

    wav_path = Path(wav_path)
    record = dict(provenance)
    record["audio_sha256"] = sha256_file(wav_path)
    side = wav_path.with_suffix(".provenance.json")
    side.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return side


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class VerificationReport:
    has_ai_metadata: bool
    metadata: dict
    sidecar_found: bool
    sidecar_hash_matches: bool | None
    detection: DetectionResult | None

    @property
    def is_ai_generated_by_studio(self) -> bool:
        return self.has_ai_metadata or bool(self.detection and self.detection.detected) or bool(self.sidecar_hash_matches)

    def as_markdown(self) -> str:
        lines = []
        lines.append("### Verdict")
        lines.append(
            "🤖 **Evidence this audio was generated by this studio.**"
            if self.is_ai_generated_by_studio
            else "No evidence found. This does NOT prove the audio is human: watermarks and metadata are easy to strip."
        )
        lines.append("\n### Checks")
        lines.append(f"- WAV metadata tag: {'✅ present' if self.has_ai_metadata else '❌ not found'}")
        if self.metadata:
            for k, v in self.metadata.items():
                lines.append(f"    - `{k}`: {v}")
        if self.sidecar_found:
            if self.sidecar_hash_matches:
                lines.append("- Provenance sidecar: ✅ found, and the audio hash matches (file unmodified)")
            else:
                lines.append("- Provenance sidecar: ⚠️ found, but the audio hash does NOT match (file was edited or re-encoded)")
        else:
            lines.append("- Provenance sidecar: not found next to the file")
        if self.detection is not None:
            lines.append("- Inaudible watermark: " + self.detection.as_markdown())
        return "\n".join(lines)


def verify_audio(wav_path: str | Path, key: str | None = None) -> VerificationReport:
    """Check a file for all three disclosure layers (layer 1 is audible, so it is not machine-checked)."""
    from .audio_io import load_audio, sha256_file

    wav_path = Path(wav_path)
    meta = {}
    try:
        meta = read_wav_metadata(wav_path)
    except Exception:
        pass
    has_ai = AI_TAG_TITLE.lower() in meta.get("title", "").lower() or "ai-generated" in meta.get("comment", "").lower()

    side = wav_path.with_suffix(".provenance.json")
    sidecar_found, hash_ok = side.exists(), None
    if sidecar_found:
        try:
            rec = json.loads(side.read_text(encoding="utf-8"))
            hash_ok = rec.get("audio_sha256") == sha256_file(wav_path)
        except Exception:
            hash_ok = False

    detection = None
    if key:
        y, sr = load_audio(wav_path, sr=None)
        detection = detect_spread_spectrum(y, sr, key)

    return VerificationReport(has_ai, meta, sidecar_found, hash_ok, detection)
