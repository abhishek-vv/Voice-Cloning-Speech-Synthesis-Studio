"""Voice Cloning & Speech Synthesis Studio.

Modules
-------
config      shared constants (FFT sizes, languages, limits)
audio_io    loading / saving / normalising / validating audio
analyzer    FFT, Mel-spectrogram, pitch tracking, feature extraction
visualize   matplotlib figures (single-clip and side-by-side comparison)
denoise     reference-audio preprocessing (high-pass, trim, noisereduce)
watermark   audible chime + spread-spectrum watermark + WAV metadata
consent     consent statement, consent log, text guard
synth       tiny source-filter voice synthesiser (tests, samples, mock backend)
cloner      voice backends: XTTS-v2 (real) and Mock (offline stand-in)
pipeline    end-to-end orchestration: validate -> clean -> clone -> mark -> save
"""

__version__ = "1.0.0"
