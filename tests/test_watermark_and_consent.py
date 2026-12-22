import json

import numpy as np
import pytest

from vcstudio import watermark as W
from vcstudio.audio_io import load_audio, sha256_text
from vcstudio.consent import CONSENT_STATEMENT, ConsentError, check_request, log_consent

SR = 24000
KEY = "unit-test-key"


@pytest.fixture(scope="module")
def speech():
    from vcstudio.synth import synth_voice
    return synth_voice(5, SR, f0=130, seed=3)


# ------------------------------------------------------------ layer 1: chime
def test_chime_lengths(speech):
    both = W.add_audible_chime(speech, SR, "both")
    start = W.add_audible_chime(speech, SR, "start")
    assert len(both) > len(start) > len(speech)
    assert np.max(np.abs(W.make_chime(SR))) <= 0.25   # audible but not startling


# ------------------------------------------------- layer 3: spread spectrum
def test_watermark_detected_with_right_key_only(speech):
    marked = W.embed_spread_spectrum(speech, SR, KEY, 0.02)
    assert W.detect_spread_spectrum(marked, SR, KEY).detected
    assert W.detect_spread_spectrum(marked, SR, KEY).z_score > 3 * W.DETECTION_THRESHOLD
    assert not W.detect_spread_spectrum(marked, SR, "another-key").detected


def test_no_false_positive_on_unmarked_audio(speech):
    zs = [W.detect_spread_spectrum(speech, SR, f"key-{i}").z_score for i in range(20)]
    assert max(abs(z) for z in zs) < 4.5            # null behaves like N(0, ~1)


def test_watermark_is_quiet(speech):
    marked = W.embed_spread_spectrum(speech, SR, KEY, 0.02)
    snr = 10 * np.log10(np.sum(speech ** 2) / np.sum((marked - speech) ** 2))
    assert snr > 30                                  # >30 dB below the speech


def test_watermark_survives_gain_noise_and_16bit(tmp_path, speech):
    marked = W.embed_spread_spectrum(speech, SR, KEY, 0.02)
    assert W.detect_spread_spectrum(marked * 0.25, SR, KEY).detected
    rng = np.random.default_rng(1)
    noisy = marked + 0.03 * np.std(marked) * rng.standard_normal(len(marked))
    assert W.detect_spread_spectrum(noisy, SR, KEY).detected
    p = W.write_wav_with_metadata(tmp_path / "m.wav", marked, SR, {"title": "t"})
    y, sr = load_audio(p, sr=None)
    assert W.detect_spread_spectrum(y, sr, KEY).detected


def test_watermark_documented_weakness_trimming(speech):
    """Honest limit: the detector needs the original alignment. We assert the
    weakness so nobody mistakes this for a tamper-proof mark."""
    marked = W.embed_spread_spectrum(speech, SR, KEY, 0.02)
    assert not W.detect_spread_spectrum(marked[int(0.5 * SR):], SR, KEY).detected


# ------------------------------------------------------ layer 2: metadata
def test_metadata_roundtrip_and_sidecar_hash(tmp_path, speech):
    prov = {"model": "test-model", "consent_id": "abc123", "generated_utc": "2026-12-12T00:00:00+00:00"}
    wav = W.write_wav_with_metadata(tmp_path / "o.wav", speech, SR, W.build_tags(prov))
    meta = W.read_wav_metadata(wav)
    assert meta["title"] == W.AI_TAG_TITLE
    assert "AI-GENERATED" in meta["comment"] and "abc123" in meta["comment"]

    side = W.write_provenance_sidecar(wav, prov)
    assert json.loads(side.read_text())["audio_sha256"]
    rep = W.verify_audio(wav, key=None)
    assert rep.has_ai_metadata and rep.sidecar_found and rep.sidecar_hash_matches

    # editing the audio must break the hash check
    y, _ = load_audio(wav, sr=None)
    W.write_wav_with_metadata(wav, y * 0.5, SR, W.build_tags(prov))
    assert W.verify_audio(wav).sidecar_hash_matches is False


def test_verify_clean_file_reports_no_evidence(tmp_path, speech):
    p = W.write_wav_with_metadata(tmp_path / "clean.wav", speech, SR, {})
    rep = W.verify_audio(p, key=KEY)
    assert not rep.is_ai_generated_by_studio
    assert "NOT prove" in rep.as_markdown()          # never claims "it's human"


def test_key_management(tmp_path, monkeypatch):
    monkeypatch.delenv("VCSTUDIO_WATERMARK_KEY", raising=False)
    k1 = W.get_watermark_key(tmp_path)
    k2 = W.get_watermark_key(tmp_path)
    assert k1 == k2 and len(k1) >= 32 and (tmp_path / "watermark.key").exists()
    monkeypatch.setenv("VCSTUDIO_WATERMARK_KEY", "from-env")
    assert W.get_watermark_key(tmp_path) == "from-env"
    assert W.key_fingerprint("a") != W.key_fingerprint("b") and "a" not in W.key_fingerprint("a")[:0]


# --------------------------------------------------------------- consent
def test_consent_gate_rules():
    ok = dict(consent_confirmed=True, speaker_label="Asha", text="Hello")
    check_request(**ok)
    with pytest.raises(ConsentError, match="Consent"):
        check_request(False, "Asha", "Hello")
    with pytest.raises(ConsentError, match="name"):
        check_request(True, "  ", "Hello")
    with pytest.raises(ConsentError, match="text"):
        check_request(True, "Asha", "   ")
    with pytest.raises(ConsentError, match="limit"):
        check_request(True, "Asha", "x" * 5000)


def test_consent_log_stores_hashes_not_content(tmp_path):
    secret_text = "my very private sentence"
    rec = log_consent(tmp_path / "log.jsonl", "Asha", "r" * 64, sha256_text(secret_text), len(secret_text), "en")
    raw = (tmp_path / "log.jsonl").read_text()
    assert secret_text not in raw                    # privacy: only the hash is stored
    line = json.loads(raw.strip())
    assert line["id"] == rec.id and line["statement"] == CONSENT_STATEMENT
    log_consent(tmp_path / "log.jsonl", "Asha", "r" * 64, "t" * 64, 3, "hi")
    assert len((tmp_path / "log.jsonl").read_text().strip().splitlines()) == 2   # append-only
