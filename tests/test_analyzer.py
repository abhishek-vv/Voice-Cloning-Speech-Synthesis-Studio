import numpy as np
import pytest

from vcstudio import config as C
from vcstudio.analyzer import (
    compute_average_spectrum,
    compute_mel_db,
    extract_features,
    features_rows,
    track_pitch,
)


def test_mel_shape_and_db_range(voice_a, sr):
    mel = compute_mel_db(voice_a, sr)
    assert mel.shape[0] == C.ANALYSIS.n_mels
    expected_frames = 1 + len(voice_a) // C.ANALYSIS.hop_length
    assert mel.shape[1] == expected_frames
    assert mel.max() <= 0.0 + 1e-6          # referenced to its own maximum
    assert mel.min() >= -C.ANALYSIS.top_db - 1e-6


def test_pitch_tracker_recovers_known_f0(voice_a, voice_b, sr):
    for y, f0 in ((voice_a, 120.0), (voice_b, 220.0)):
        _, track, voiced = track_pitch(y, sr)
        med = np.nanmedian(track)
        assert abs(med - f0) / f0 < 0.04, f"median {med:.1f} vs {f0}"
        assert voiced.mean() > 0.5


def test_higher_voice_has_higher_pitch_and_brightness(voice_a, voice_b, sr):
    fa, fb = extract_features(voice_a, sr), extract_features(voice_b, sr)
    assert fb.f0_median_hz > fa.f0_median_hz * 1.5
    assert fb.spectral_centroid_hz > fa.spectral_centroid_hz


def test_average_spectrum_is_normalised(voice_a, sr):
    freqs, db = compute_average_spectrum(voice_a, sr)
    assert len(freqs) == len(db) == C.ANALYSIS.n_fft // 2 + 1
    assert db.max() == pytest.approx(0.0, abs=1e-6)
    assert freqs[-1] == pytest.approx(sr / 2)


def test_features_rows_layout(voice_a, voice_b, sr):
    fa, fb = extract_features(voice_a, sr, with_pitch=False), extract_features(voice_b, sr, with_pitch=False)
    rows = features_rows(fa, fb)
    assert all(len(r) == 4 for r in rows)    # label, A, B, unit
    assert rows[0][0] == "Duration" and rows[0][1] == pytest.approx(5.0)
    pitch_row = next(r for r in rows if r[0].startswith("Pitch, median"))
    assert pitch_row[1] == "n/a"             # pitch skipped -> honest "n/a", not a fake number
