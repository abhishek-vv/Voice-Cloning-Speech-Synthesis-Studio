#!/usr/bin/env python3
"""Generate synthetic sample voices so Week 1 works with no microphone.

    python scripts/make_sample_audio.py

Writes to samples/:
    voice_a_low.wav        ~120 Hz pitch, lower formants   (stand-in for "your voice")
    voice_b_high.wav       ~220 Hz pitch, higher formants  (stand-in for "a friend's voice")
    voice_a_noisy.wav      voice A with background noise   (to demo noise reduction)

These are synthetic source-filter signals, not recordings of real people.
Replace them with your own recordings for the real demo.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vcstudio.audio_io import save_wav  # noqa: E402
from vcstudio.synth import synth_voice  # noqa: E402

SR = 22050
out = ROOT / "samples"
out.mkdir(exist_ok=True)

save_wav(out / "voice_a_low.wav", synth_voice(8, SR, f0=120, formant_scale=1.00, seed=1), SR)
save_wav(out / "voice_b_high.wav", synth_voice(8, SR, f0=220, formant_scale=1.18, seed=2), SR)
save_wav(out / "voice_a_noisy.wav", synth_voice(8, SR, f0=120, formant_scale=1.00, seed=1, noise_level=0.35), SR)
print("wrote", *sorted(p.name for p in out.glob("*.wav")), sep="\n  ")
