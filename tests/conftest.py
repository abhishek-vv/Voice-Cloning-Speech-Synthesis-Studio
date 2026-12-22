import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# deterministic watermark key for every test (never touches .vcstudio/)
os.environ["VCSTUDIO_WATERMARK_KEY"] = "pytest-watermark-key"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from vcstudio.audio_io import save_wav  # noqa: E402
from vcstudio.synth import synth_voice  # noqa: E402

SR = 22050


@pytest.fixture(scope="session")
def sr():
    return SR


@pytest.fixture(scope="session")
def voice_a():
    """~120 Hz synthetic voice, 5 s."""
    return synth_voice(5, SR, f0=120, formant_scale=1.0, seed=1)


@pytest.fixture(scope="session")
def voice_b():
    """~220 Hz synthetic voice, brighter formants, 5 s."""
    return synth_voice(5, SR, f0=220, formant_scale=1.18, seed=2)


@pytest.fixture(scope="session")
def wav_a(tmp_path_factory, voice_a):
    p = tmp_path_factory.mktemp("wav") / "voice_a.wav"
    save_wav(p, voice_a, SR)
    return p


@pytest.fixture(scope="session")
def wav_b(tmp_path_factory, voice_b):
    p = tmp_path_factory.mktemp("wav") / "voice_b.wav"
    save_wav(p, voice_b, SR)
    return p


@pytest.fixture(scope="session")
def wav_noisy(tmp_path_factory):
    p = tmp_path_factory.mktemp("wav") / "noisy.wav"
    save_wav(p, synth_voice(6, SR, f0=150, seed=4, noise_level=0.3), SR)
    return p
