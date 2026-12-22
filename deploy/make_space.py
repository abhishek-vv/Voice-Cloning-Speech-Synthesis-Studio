#!/usr/bin/env python3
"""Build a ready-to-upload Hugging Face Space folder.

    python deploy/make_space.py                 # demo Space (free CPU, NOT real cloning)
    python deploy/make_space.py --real          # real XTTS-v2 (needs a GPU Space, paid hardware)
    python deploy/make_space.py --out my_space

Then create a Space (SDK: Gradio) on huggingface.co and upload the folder's contents,
or:  cd my_space && git init && git remote add space https://huggingface.co/spaces/<you>/<name> && git add . && git commit -m init && git push space HEAD:main

For real cloning also set, in the Space's Settings -> Variables and secrets:
    VCSTUDIO_ACCEPT_CPML = 1       (accepts the non-commercial Coqui licence)
    VCSTUDIO_AUTH        = user:password   (strongly recommended: stops strangers cloning voices)
    VCSTUDIO_WATERMARK_KEY = <a long random secret>
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRADIO_SDK = "5.50.0"

README = f"""---
title: Voice Cloning Studio
emoji: 🎙️
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: {GRADIO_SDK}
app_file: app.py
pinned: false
license: mit
---

# Voice Cloning & Speech Synthesis Studio

Clone a voice from a short clip, hear new text spoken, and compare spectrograms.
{{mode_note}}

Only clone your own voice or one you have permission for. Generated audio carries AI-disclosure marks.
XTTS-v2 weights are under the Coqui Public Model License (non-commercial).
"""

REQ_DEMO = ["numpy", "scipy", "librosa", "soundfile", "matplotlib", "noisereduce"]
REQ_REAL = REQ_DEMO + ["torch", "torchaudio", "coqui-tts>=0.27,<0.29", "transformers>=4.57,<5"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hf_space")
    ap.add_argument("--real", action="store_true", help="include real-cloning dependencies (needs a GPU Space)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    shutil.copy(ROOT / "app.py", out / "app.py")
    shutil.copy(ROOT / "ETHICS.md", out / "ETHICS.md")
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "samples", out / "samples")
    (out / "outputs").mkdir()
    (out / "outputs" / ".gitkeep").write_text("")

    note = ("**Mode: real cloning (XTTS-v2).**" if args.real
            else "**Mode: demo.** This Space has no GPU model, so the output is a robotic stand-in, not a cloned voice.")
    (out / "README.md").write_text(README.replace("{mode_note}", note), encoding="utf-8")
    (out / "requirements.txt").write_text("\n".join(REQ_REAL if args.real else REQ_DEMO) + "\n")
    (out / "packages.txt").write_text("libsndfile1\nffmpeg\n")   # system libraries for audio files
    print(f"Built {out}/  ({'real' if args.real else 'demo'} mode). Upload its contents to a Hugging Face Space (SDK: Gradio).")


if __name__ == "__main__":
    main()
