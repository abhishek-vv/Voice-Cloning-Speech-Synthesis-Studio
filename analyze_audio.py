#!/usr/bin/env python3
"""Week 1 deliverable: audio analyzer script.

Loads a .wav file and writes its waveform, FFT spectrum, Mel-spectrogram and
pitch contour as PNGs. Run ``python analyze_audio.py --help`` for options.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vcstudio.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
