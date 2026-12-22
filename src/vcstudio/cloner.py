"""Voice backends: the part that actually turns (reference voice + text) into speech.

Two backends share one tiny interface:

``XTTSBackend``  real zero-shot voice cloning with Coqui XTTS-v2 (needs PyTorch + weights, GPU advised)
``MockBackend``  offline stand-in built on :mod:`vcstudio.synth`. It does NOT clone anything:
                 it makes a robotic, vowel-only "voice" whose pitch follows the reference,
                 so the UI, watermarking and tests can run on any laptop.

How XTTS-v2 clones a voice (the explanation to give in your demo)
-----------------------------------------------------------------
1. The reference clip (3-30 s) is converted to a Mel-spectrogram.
2. A *conditioning encoder* compresses it into a fixed-size **speaker embedding**
   (conditioning latents): a vector summarising timbre, accent and speaking style.
3. The text is tokenised (with a language tag) and a GPT-style autoregressive model
   predicts a sequence of discrete audio tokens, conditioned on that embedding.
4. A HiFi-GAN-style neural vocoder decodes the tokens into a 24 kHz waveform.
No training on the target speaker is needed: this is why it is called *zero-shot*.
"""

from __future__ import annotations

import os
import threading
from typing import Protocol

import numpy as np

from . import config as C


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot be loaded (e.g. PyTorch/TTS not installed)."""


class VoiceBackend(Protocol):
    name: str
    model: str
    sample_rate: int
    is_real_cloning: bool

    def synthesize(self, text: str, reference_wavs: list[str], language: str) -> np.ndarray: ...


# --------------------------------------------------------------------------
# Real backend
# --------------------------------------------------------------------------


class XTTSBackend:
    """Coqui XTTS-v2 via the maintained ``coqui-tts`` package."""

    name = "xtts"
    model = C.XTTS_MODEL_NAME
    is_real_cloning = True

    def __init__(self, device: str | None = None, agree_to_license: bool | None = None):
        try:
            import torch
            from TTS.api import TTS  # provided by `coqui-tts`
        except Exception as e:  # ImportError, or binary incompatibilities
            raise BackendUnavailable(
                "XTTS-v2 needs PyTorch and the `coqui-tts` package. Install with:\n"
                "  pip install torch torchaudio\n"
                "  pip install -r requirements-tts.txt\n"
                f"(import error: {type(e).__name__}: {e})"
            ) from e

        # The XTTS-v2 weights are under the Coqui Public Model License (non-commercial).
        # The library asks you to accept it on first download; this opt-in lets
        # non-interactive environments (Colab, servers) proceed. Only set it
        # after you have read https://coqui.ai/cpml.
        if agree_to_license or os.environ.get("VCSTUDIO_ACCEPT_CPML") == "1":
            os.environ.setdefault("COQUI_TOS_AGREED", "1")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tts = TTS(C.XTTS_MODEL_NAME).to(self.device)
        try:
            self.sample_rate = int(self._tts.synthesizer.output_sample_rate)
        except Exception:
            self.sample_rate = C.XTTS_SAMPLE_RATE
        self._lock = threading.Lock()  # the model is not thread-safe

    def synthesize(self, text: str, reference_wavs: list[str], language: str) -> np.ndarray:
        if language not in C.XTTS_LANGUAGES:
            raise ValueError(f"Unsupported language '{language}'. Choose from: {', '.join(C.XTTS_LANGUAGES)}")
        with self._lock:
            wav = self._tts.tts(
                text=text,
                speaker_wav=list(reference_wavs),
                language=language,
                split_sentences=True,
            )
        return np.asarray(wav, dtype=np.float32)


# --------------------------------------------------------------------------
# Offline stand-in
# --------------------------------------------------------------------------


class MockBackend:
    """Deterministic fake 'cloner' for development and tests. NOT real cloning."""

    name = "mock"
    model = "MockBackend (synthetic vowels, NOT voice cloning)"
    sample_rate = C.XTTS_SAMPLE_RATE
    is_real_cloning = False

    def synthesize(self, text: str, reference_wavs: list[str], language: str) -> np.ndarray:
        from .analyzer import extract_features
        from .audio_io import load_audio
        from .synth import synth_voice

        y_ref, sr_ref = load_audio(reference_wavs[0], sr=C.ANALYSIS.sr)
        f = extract_features(y_ref, sr_ref)
        f0 = f.f0_median_hz if not np.isnan(f.f0_median_hz) else 140.0
        # crude "timbre" mapping: shift formants with pitch (higher voices -> shorter tract)
        scale = float(np.clip((f0 / 125.0) ** 0.5, 0.85, 1.3))
        n_chars = len(text.replace(" ", ""))
        duration = float(np.clip(0.075 * n_chars, 1.5, 60.0))
        seed = int.from_bytes(text.encode("utf-8")[:4].ljust(4, b"\0"), "little") % 10_000
        return synth_voice(duration, self.sample_rate, f0=f0, formant_scale=scale, syllable_rate=4.0, seed=seed)


# --------------------------------------------------------------------------
# Factory with caching
# --------------------------------------------------------------------------

_CACHE: dict[str, VoiceBackend] = {}
_CACHE_LOCK = threading.Lock()


def get_backend(name: str = "auto", **kwargs) -> VoiceBackend:
    """Return a (cached) backend. ``auto`` tries XTTS and falls back to Mock."""
    name = name.lower()
    with _CACHE_LOCK:
        if name in _CACHE:
            return _CACHE[name]
        if name == "mock":
            backend: VoiceBackend = MockBackend()
        elif name == "xtts":
            backend = XTTSBackend(**kwargs)
        elif name == "auto":
            try:
                backend = XTTSBackend(**kwargs)
            except BackendUnavailable:
                backend = MockBackend()
        else:
            raise ValueError("backend must be one of: auto, xtts, mock")
        _CACHE[name] = backend
        return backend
