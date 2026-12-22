import json
import os

import numpy as np
import pytest

from vcstudio import watermark as W
from vcstudio.cli import main as cli_main
from vcstudio.cloner import BackendUnavailable, MockBackend, XTTSBackend, get_backend
from vcstudio.consent import ConsentError
from vcstudio.pipeline import CloneRequest, run_clone

KEY = os.environ["VCSTUDIO_WATERMARK_KEY"]


def _req(wav, tmp_path, **kw):
    base = dict(
        reference_path=str(wav), text="Hello, this is a short test of the studio.", language="en",
        speaker_label="Tester", consent_confirmed=True, output_dir=tmp_path / "out",
    )
    base.update(kw)
    return CloneRequest(**base)


# ---------------------------------------------------------------- pipeline
def test_pipeline_end_to_end(tmp_path, wav_a):
    stages = []
    res = run_clone(_req(wav_a, tmp_path), MockBackend(), on_stage=lambda f, m: stages.append((f, m)))
    assert res.output_path.exists() and res.provenance_path.exists() and res.cleaned_reference_path.exists()
    assert [f for f, _ in stages] == sorted(f for f, _ in stages) and len(stages) == 5

    # voice carries the reference pitch (this is what the *mock* does; real XTTS is tested on a GPU)
    assert abs(res.features_output.f0_median_hz - res.features_reference.f0_median_hz) < 12

    # every disclosure layer is present on the saved file
    rep = W.verify_audio(res.output_path, key=KEY)
    assert rep.has_ai_metadata and rep.sidecar_hash_matches and rep.detection.detected

    prov = json.loads(res.provenance_path.read_text())
    assert prov["real_voice_cloning"] is False and prov["backend"] == "mock"
    assert prov["disclosure"]["audible_chime"] and prov["disclosure"]["key_fingerprint"]
    assert KEY not in json.dumps(prov)               # the secret key never leaks into provenance
    assert (tmp_path / "out" / "consent_log.jsonl").exists()


def test_pipeline_disclosure_toggles(tmp_path, wav_a):
    res = run_clone(_req(wav_a, tmp_path, add_chime=False, add_spread_spectrum=False), MockBackend())
    assert not W.verify_audio(res.output_path, key=KEY).detection.detected
    assert len(res.audio) == len(res.voice_audio)    # no chime padding added
    assert W.verify_audio(res.output_path).has_ai_metadata   # metadata is always on


def test_pipeline_refuses_without_consent_and_logs_nothing(tmp_path, wav_a):
    with pytest.raises(ConsentError):
        run_clone(_req(wav_a, tmp_path, consent_confirmed=False), MockBackend())
    assert not (tmp_path / "out" / "consent_log.jsonl").exists()
    assert not list((tmp_path / "out").glob("clone_*.wav"))


def test_pipeline_rejects_bad_inputs(tmp_path, wav_a, sr):
    from vcstudio.audio_io import save_wav
    from vcstudio.synth import synth_voice
    short = tmp_path / "short.wav"
    save_wav(short, synth_voice(1.5, sr, seed=2), sr)
    with pytest.raises(ValueError, match="only"):
        run_clone(_req(short, tmp_path), MockBackend())
    with pytest.raises(ValueError, match="Unsupported language"):
        run_clone(_req(wav_a, tmp_path, language="xx"), MockBackend())


# ----------------------------------------------------------------- backends
def test_backend_factory_and_graceful_fallback():
    assert get_backend("mock").is_real_cloning is False
    assert get_backend("auto").name in ("xtts", "mock")        # never crashes without PyTorch
    with pytest.raises(ValueError):
        get_backend("nonsense")


def test_xtts_backend_gives_actionable_error_when_not_installed():
    try:
        import TTS  # noqa: F401
        pytest.skip("coqui-tts is installed here; real-model path is exercised on a GPU")
    except ImportError:
        with pytest.raises(BackendUnavailable, match="requirements-tts.txt"):
            XTTSBackend()


# --------------------------------------------------------------------- CLI
def test_cli_writes_outputs_and_flags_take_effect(tmp_path, wav_a, wav_b, capsys):
    out = tmp_path / "cli"
    assert cli_main([str(wav_a), "--compare", str(wav_b), "--out", str(out), "--dpi", "50", "--save-npy"]) == 0
    names = {p.name for p in out.iterdir()}
    assert {"voice_a_mel.png", "voice_a_analysis.png", "voice_b_mel.png", "compare_voice_a_vs_voice_b.png"} <= names
    assert np.load(out / "voice_a_mel.npy").shape[0] == 128
    printed = capsys.readouterr().out
    assert "Pitch, median" in printed

    out2 = tmp_path / "cli2"
    assert cli_main([str(wav_a), "--out", str(out2), "--n-mels", "64", "--mel-only", "--save-npy", "--dpi", "50"]) == 0
    assert np.load(out2 / "voice_a_mel.npy").shape[0] == 64


def test_cli_missing_file(tmp_path):
    assert cli_main([str(tmp_path / "nope.wav"), "--out", str(tmp_path)]) == 2


# ---------------------------------------------------------------- web API
gradio = pytest.importorskip("gradio")
client_mod = pytest.importorskip("gradio_client")


@pytest.fixture(scope="module")
def live_app():
    import app as A

    demo, kw = A.build_app(MockBackend())
    demo.launch(prevent_thread_lock=True, quiet=True, server_name="127.0.0.1", **kw)
    c = client_mod.Client(demo.local_url, verbose=False)
    yield c
    demo.close()


def _path(x):
    return x if isinstance(x, str) else x["path"]


def test_web_generate_analyze_verify(live_app, wav_a, wav_b):
    h = client_mod.handle_file
    # consent refused through the real HTTP API
    with pytest.raises(Exception, match="Consent"):
        live_app.predict(h(str(wav_a)), "Hello there.", "en", True, 0.8, True, True, 0.02, "Tester", False, api_name="/generate")

    audio, plot, table, status, prov, files = live_app.predict(
        h(str(wav_a)), "Hello from the web API test.", "en", True, 0.8, True, True, 0.02, "Tester", True, api_name="/generate")
    assert os.path.exists(_path(audio)) and len(files) == 2 and plot["type"] == "matplotlib"
    assert table["headers"] == ["Feature", "Original", "Generated", "Unit"] and len(table["data"]) == 11
    assert "NOT a cloned voice" in status                       # demo backend is never disguised
    assert prov["disclosure"]["spread_spectrum"] is True

    verdict = live_app.predict(h(_path(audio)), api_name="/verify")
    assert "Evidence this audio was generated" in verdict and "Watermark detected" in verdict

    fig, df = live_app.predict(h(str(wav_a)), h(str(wav_b)), True, api_name="/analyze")
    assert df["value"]["headers"][1:3] == ["voice_a", "voice_b"]
    f0_row = next(r for r in df["value"]["data"] if r[0].startswith("Pitch, median"))
    assert f0_row[2] > 1.5 * f0_row[1]
