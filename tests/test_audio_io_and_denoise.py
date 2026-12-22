import numpy as np
import pytest

from vcstudio import config as C
from vcstudio.audio_io import (
    load_audio,
    peak_normalize,
    save_wav,
    sha256_file,
    trim_silence,
    validate_reference,
)
from vcstudio.denoise import (
    estimate_noise_profile,
    highpass,
    preprocess_reference,
    reduce_noise,
)
from vcstudio.synth import synth_voice


# ----------------------------------------------------------------- audio_io
def test_wav_roundtrip(tmp_path, voice_a, sr):
    p = save_wav(tmp_path / "x.wav", voice_a, sr)
    y, sr2 = load_audio(p, sr=None)
    assert sr2 == sr and len(y) == len(voice_a)
    assert np.max(np.abs(y - voice_a)) < 1e-3      # 16-bit quantisation only


def test_resampling_on_load(tmp_path, voice_a, sr):
    p = save_wav(tmp_path / "x.wav", voice_a, sr)
    y, sr2 = load_audio(p, sr=16000)
    assert sr2 == 16000 and abs(len(y) - len(voice_a) * 16000 / sr) < 4


def test_peak_normalize_and_silence_safe():
    y = np.array([0.1, -0.2, 0.05], dtype=np.float32)
    assert np.max(np.abs(peak_normalize(y, 0.9))) == pytest.approx(0.9)
    z = np.zeros(10, dtype=np.float32)
    assert np.array_equal(peak_normalize(z), z)    # never amplifies silence into NaN


def test_trim_silence(voice_a, sr):
    padded = np.concatenate([np.zeros(sr), voice_a, np.zeros(sr)])
    assert len(trim_silence(padded)) < len(padded) - sr


def test_validate_reference_rules(voice_a, sr):
    good = validate_reference(voice_a, sr)
    assert good.ok and not any("clipping" in w for w in good.warnings)

    short = validate_reference(voice_a[: sr], sr)  # 1 s
    assert not short.ok and any("only" in w for w in short.warnings)

    clipped = validate_reference(np.clip(voice_a * 20, -1, 1), sr)
    assert any("clipping" in w.lower() for w in clipped.warnings)

    noisy = validate_reference(synth_voice(5, sr, seed=3, noise_level=1.0), sr)
    assert any("SNR" in w for w in noisy.warnings)


def test_snr_estimate_is_sane_on_digital_silence(voice_a, sr):
    """Regression: noise-gated audio (exact-zero pauses) used to report ~180 dB."""
    from vcstudio.audio_io import SNR_CAP_DB, estimate_snr_db
    assert (voice_a == 0).mean() > 0.05                      # the clip really has digital silence
    assert 0 <= estimate_snr_db(voice_a, sr) <= SNR_CAP_DB
    assert "over 50" in validate_reference(voice_a, sr).as_markdown()


def test_sha256_is_stable(tmp_path, voice_a, sr):
    p = save_wav(tmp_path / "x.wav", voice_a, sr)
    assert sha256_file(p) == sha256_file(p) and len(sha256_file(p)) == 64


# ------------------------------------------------------------------ denoise
def _sdr(ref, est):
    """Scale-invariant signal-to-distortion ratio in dB: higher = closer to the clean signal."""
    ref, est = ref.astype(np.float64), est.astype(np.float64)
    a = np.dot(est, ref) / np.dot(ref, ref)
    return 10 * np.log10(np.sum((a * ref) ** 2) / np.sum((est - a * ref) ** 2))


def _recording(sr, noise_level, seed=0):
    """Clean synthetic voice + 0.5 s of leading room tone + noise running throughout."""
    clean = np.concatenate([np.zeros(sr // 2, dtype=np.float32), synth_voice(6, sr, f0=140, seed=7)])
    rng = np.random.default_rng(seed)
    return clean, (clean + noise_level * rng.standard_normal(len(clean))).astype(np.float32)


def test_noise_profile_denoising_improves_noisy_recordings(sr):
    for level in (0.05, 0.10):
        clean, noisy = _recording(sr, level)
        profile = estimate_noise_profile(noisy, sr)
        assert profile is not None, f"room tone should be found at noise {level}"
        out = reduce_noise(noisy, sr, strength=0.8, noise_profile=profile)
        assert _sdr(clean, out) > _sdr(clean, noisy) + 4.0     # measured gain: about +6 dB


def test_adaptive_fallback_still_helps_when_no_profile(sr):
    clean, noisy = _recording(sr, 0.20)                        # so noisy that no clean sample exists
    assert estimate_noise_profile(noisy, sr) is None
    out = reduce_noise(noisy, sr, strength=0.8)
    assert _sdr(clean, out) > _sdr(clean, noisy) + 1.0         # measured gain: about +2 dB


def test_noise_profile_is_rejected_when_untrustworthy(voice_a, sr):
    rng = np.random.default_rng(0)
    t = np.arange(6 * sr) / sr
    wobbly = rng.standard_normal(len(t)) * (0.05 + 0.5 * np.abs(np.sin(2 * np.pi * 3 * t)) ** 2)
    assert estimate_noise_profile(wobbly.astype(np.float32), sr) is None     # fluctuating = speech-like
    assert estimate_noise_profile(voice_a, sr) is None                      # digital-silence gaps
    assert estimate_noise_profile(voice_a[:2000], sr) is None               # too short


def test_preprocess_skips_denoising_on_clean_audio(tmp_path, sr):
    """On clean audio (~30 dB SNR) the denoiser removes more voice than noise (measured -3.7 dB), so it must stay off."""
    clean, nearly_clean = _recording(sr, 0.006)
    wav = tmp_path / "clean.wav"
    save_wav(wav, nearly_clean, sr)
    res = preprocess_reference(wav, tmp_path / "out.wav", denoise=True, strength=0.8)
    assert any("skipped" in step for step in res.steps)
    assert res.used_noise_profile is False


def test_strength_zero_is_identity(voice_a, sr):
    assert np.array_equal(reduce_noise(voice_a, sr, strength=0.0), voice_a)


def test_highpass_kills_rumble(sr):
    t = np.arange(sr * 2) / sr
    rumble = np.sin(2 * np.pi * 30 * t).astype(np.float32)
    voice_band = np.sin(2 * np.pi * 400 * t).astype(np.float32)
    out = highpass(rumble + voice_band, sr)
    spec = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(len(out), 1 / sr)
    assert spec[np.argmin(abs(freqs - 30))] < 0.02 * spec[np.argmin(abs(freqs - 400))]


def test_preprocess_reference_pipeline(tmp_path, wav_noisy):
    res = preprocess_reference(wav_noisy, tmp_path / "clean.wav", denoise=True, strength=0.8)
    assert res.path.exists()
    assert any("noise reduction" in s for s in res.steps)
    assert res.report_after.est_snr_db >= res.report_before.est_snr_db   # proxy metric (see audio_io)
    assert np.max(np.abs(res.audio)) == pytest.approx(0.95, abs=1e-3)


def test_preprocess_skips_denoising_on_studio_clean_clip_without_profile(tmp_path, wav_a):
    """Digital-silence pauses give no noise profile, but the clip is obviously clean."""
    res = preprocess_reference(wav_a, tmp_path / "o.wav", denoise=True)
    assert any("skipped" in step for step in res.steps)


def test_preprocess_caps_long_clips(tmp_path, sr):
    long_wav = tmp_path / "long.wav"
    save_wav(long_wav, synth_voice(40, sr, seed=9), sr)
    res = preprocess_reference(long_wav, tmp_path / "c.wav", denoise=False)
    assert len(res.audio) / res.sr <= C.REF_MAX_SECONDS + 0.01
    assert any("cut to first" in s for s in res.steps)
