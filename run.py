#!/usr/bin/env python3
"""One command to start the studio, every time:

    python run.py                 # demo mode (works on any computer)
    python run.py --real          # real XTTS-v2 cloning (needs a GPU; first run downloads ~2 GB)
    python run.py --auth me:pw    # any other option is passed straight to app.py

It checks your Python version, installs anything missing (through `python -m pip`, which
also works where the `pip` command is blocked), then opens the studio in your browser.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = {"numpy": "numpy", "scipy": "scipy", "librosa": "librosa", "soundfile": "soundfile",
        "matplotlib": "matplotlib", "noisereduce": "noisereduce", "gradio": "gradio"}


def missing(mods: dict[str, str]) -> list[str]:
    return [pkg for mod, pkg in mods.items() if importlib.util.find_spec(mod) is None]


def pip(*args: str) -> None:
    cmd = [sys.executable, "-m", "pip", "install", *args]
    print("->", " ".join(cmd))
    if subprocess.call(cmd) != 0:
        sys.exit("\nInstall failed. If Windows says an 'Application Control policy' blocked a file, "
                 "your PC forbids running these libraries: use the Colab launcher instead (see docs/HOSTING.md).")


def main() -> None:
    args = sys.argv[1:]
    real = "--real" in args
    args = [a for a in args if a != "--real"]

    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is required (you have {sys.version.split()[0]}).")
    if sys.version_info >= (3, 14):
        print("Note: Python 3.14+ is very new and some audio libraries may not have builds for it yet. "
              "Python 3.11 or 3.12 is the safest choice.\n")

    todo = missing(CORE)
    if todo:
        print("Installing missing packages:", ", ".join(todo))
        pip("-r", str(ROOT / "requirements.txt"))
    if real:
        if missing({"TTS": "coqui-tts", "torch": "torch"}):
            print("Installing the real-cloning packages (large download) ...")
            pip("torch", "torchaudio")
            pip("-r", str(ROOT / "requirements-tts.txt"))
        args = ["--backend", "xtts", "--accept-cpml", *args]
        print("Real cloning selected: by continuing you accept the Coqui Public Model License "
              "(non-commercial): https://coqui.ai/cpml\n")

    cmd = [sys.executable, str(ROOT / "app.py"), "--open", *args]
    print("Starting the studio ... press Ctrl+C to stop.\n")
    try:
        sys.exit(subprocess.call(cmd))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
