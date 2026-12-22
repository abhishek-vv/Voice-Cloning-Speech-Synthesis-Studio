"""Shared constants. Keeping them in one place makes the DSP parameters easy to
explain (and tweak) when you present the project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Analysis parameters (Week 1)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalysisConfig:
    #: Sampling rate used for analysis. 22.05 kHz keeps everything up to
    #: ~11 kHz (Nyquist), which covers all speech information.
    sr: int = 22050
    #: FFT window length in samples (2048 @ 22.05 kHz = ~93 ms).
    n_fft: int = 2048
    #: Hop between successive FFT frames (512 = 75 % overlap).
    hop_length: int = 512
    #: Number of Mel bands.
    n_mels: int = 128
    #: Lowest / highest frequency shown on spectrograms.
    fmin: float = 0.0
    fmax: float = 8000.0
    #: Pitch (f0) search range for speech, in Hz (about C2 .. C6).
    f0_min: float = 65.0
    f0_max: float = 1050.0
    #: dB floor for spectrogram colour scale.
    top_db: float = 80.0


ANALYSIS = AnalysisConfig()

# --------------------------------------------------------------------------
# Reference-audio rules
# --------------------------------------------------------------------------
REF_MIN_SECONDS = 3.0       # shorter than this clones poorly
REF_IDEAL_MIN = 5.0         # sweet spot lower bound
REF_IDEAL_MAX = 15.0        # sweet spot upper bound
REF_MAX_SECONDS = 30.0      # longer clips are cut (no quality gain, slower)
REF_CLIP_WARN = 0.005       # >0.5 % of samples at full scale = clipping
REF_MIN_SNR_DB = 15.0       # below this, noise will leak into the clone

# --------------------------------------------------------------------------
# Synthesis rules
# --------------------------------------------------------------------------
MAX_TEXT_CHARS = 600
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_SAMPLE_RATE = 24000

#: Languages supported by XTTS-v2 (code -> display name).
XTTS_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "pl": "Polish",
    "tr": "Turkish",
    "ru": "Russian",
    "nl": "Dutch",
    "cs": "Czech",
    "ar": "Arabic",
    "zh-cn": "Chinese (Simplified)",
    "ja": "Japanese",
    "hu": "Hungarian",
    "ko": "Korean",
}

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
STATE_DIR = PROJECT_ROOT / ".vcstudio"

GENERATOR_NAME = "Voice Cloning & Speech Synthesis Studio"
