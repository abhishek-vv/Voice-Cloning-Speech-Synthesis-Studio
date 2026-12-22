import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from vcstudio import ui_kit as K
from vcstudio.cloner import MockBackend

ROOT = Path(__file__).resolve().parent.parent


def test_hero_has_a_real_spectrogram_image():
    uri = K.hero_spectrogram_uri()
    assert uri.startswith("data:image/png;base64,") and len(uri) > 5000
    assert "vc-playhead" in K.hero_html() and "Record" in K.hero_html()


def test_backend_notice_is_honest_for_demo_backend():
    html = K.backend_notice_html(MockBackend())
    assert "Demo mode" in html and "robotic stand-in" in html


def test_empty_state_tells_the_user_what_to_do():
    assert "Generate speech" in K.empty_state_html()


def test_friendly_errors_say_what_to_do():
    import app as A
    msg = A.friendly_error(AttributeError("'NoneType' object has no attribute 'get_seq_length'"))
    assert "transformers" in msg and "4.57" in msg
    assert "shorter text" in A.friendly_error(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert "Generation failed" in A.friendly_error(ValueError("boom"))


def test_auth_parsing():
    import app as A
    assert A._parse_auth(None) is None
    assert A._parse_auth("me:pa:ss") == ("me", "pa:ss")      # only the first colon splits
    with pytest.raises(SystemExit):
        A._parse_auth("nocolon")


def test_run_launcher_imports_and_detects_packages():
    spec = importlib.util.spec_from_file_location("run_launcher", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.missing({"numpy": "numpy", "definitely_not_a_module_xyz": "nope"}) == ["nope"]


def test_space_builder_creates_a_complete_folder(tmp_path):
    out = tmp_path / "space"
    subprocess.run([sys.executable, str(ROOT / "deploy" / "make_space.py"), "--out", str(out)], check=True, capture_output=True)
    assert (out / "app.py").exists() and (out / "src" / "vcstudio" / "pipeline.py").exists()
    readme = (out / "README.md").read_text()
    assert readme.startswith("---") and "sdk: gradio" in readme and "app_file: app.py" in readme
    reqs = (out / "requirements.txt").read_text()
    assert "librosa" in reqs and "torch" not in reqs                       # demo build stays light
    real = tmp_path / "real"
    subprocess.run([sys.executable, str(ROOT / "deploy" / "make_space.py"), "--out", str(real), "--real"], check=True, capture_output=True)
    assert "transformers>=4.57,<5" in (real / "requirements.txt").read_text()
