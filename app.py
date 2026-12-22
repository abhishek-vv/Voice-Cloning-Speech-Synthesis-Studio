#!/usr/bin/env python3
"""Voice Cloning & Speech Synthesis Studio: Gradio web app.

    python app.py                       # auto: XTTS-v2 if installed, else offline demo backend
    python app.py --backend xtts        # require the real model
    python app.py --backend mock        # offline UI demo (NOT real cloning)
    python app.py --share               # temporary public link (handy from Colab)
    python app.py --auth me:secret      # require a login (recommended for any public deployment)

Environment variables (useful on hosts such as Hugging Face Spaces):
    GRADIO_SERVER_NAME / GRADIO_SERVER_PORT   bind address / port
    VCSTUDIO_AUTH=user:password               same as --auth
    VCSTUDIO_ACCEPT_CPML=1                    accept the XTTS-v2 non-commercial licence
    VCSTUDIO_WATERMARK_KEY=...                secret key for the inaudible watermark

Tabs: Studio (clone + compare) · Analyzer · Verify · About & ethics
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from vcstudio import config as C  # noqa: E402
from vcstudio import ui_kit as K  # noqa: E402
from vcstudio import visualize as V  # noqa: E402
from vcstudio import watermark as W  # noqa: E402
from vcstudio.analyzer import extract_features, features_rows, prepare_for_analysis  # noqa: E402
from vcstudio.audio_io import load_audio, validate_reference  # noqa: E402
from vcstudio.cloner import BackendUnavailable, get_backend  # noqa: E402
from vcstudio.consent import CONSENT_STATEMENT, ConsentError  # noqa: E402
from vcstudio.pipeline import CloneRequest, run_clone  # noqa: E402

log = logging.getLogger("vcstudio")
GRADIO_MAJOR = int(gr.__version__.split(".")[0])
SAMPLE_REF = C.PROJECT_ROOT / "samples" / "voice_a_low.wav"

LANG_CHOICES = [(f"{name} ({code})", code) for code, name in C.XTTS_LANGUAGES.items()]

EXAMPLES = {
    "English": ("Hello! This is my cloned voice, speaking words I never recorded.", "en"),
    "हिन्दी": ("नमस्ते! यह मेरी क्लोन की हुई आवाज़ है, जो ऐसे शब्द बोल रही है जो मैंने कभी रिकॉर्ड नहीं किए।", "hi"),
    "Español": ("Hola, esta es mi voz clonada leyendo un texto nuevo.", "es"),
}

NO_REF_HINT = "No clip yet. Record or upload 5 to 15 seconds of clean, continuous speech from one speaker."

ABOUT_MD = """
## How the studio works

1. **Clean the reference.** High-pass filter, silence trim, and noise reduction with `noisereduce` (skipped automatically when the clip is already clean, because denoising clean audio makes it worse).
2. **Speaker embedding.** XTTS-v2's conditioning encoder turns the reference's Mel-spectrogram into a compact vector that captures timbre, accent and style.
3. **Text to speech.** A GPT-style model predicts audio tokens for your text, conditioned on that vector, and a neural vocoder renders a 24 kHz waveform. No training on the speaker is needed (zero-shot).
4. **Disclose.** An audible chime, WAV metadata with a provenance file, and an inaudible spread-spectrum watermark.
5. **Compare.** Original and generated audio on shared axes: waveform, FFT spectrum, Mel-spectrogram, pitch.

## Responsible use

* Clone **your own voice**, or one you have **explicit permission** to use.
* Never use generated audio to impersonate, deceive, harass or defraud anyone.
* Do not remove the disclosure marks. A consent log (hashes only, no audio, no text) is written to `outputs/consent_log.jsonl`.
* The marks are **not tamper-proof**, and a missing mark does not prove audio is human. See `ETHICS.md`.

## Licences

* This project's code: MIT.
* **XTTS-v2 model weights: Coqui Public Model License, non-commercial.** Do not use the output commercially.
"""


# --------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------


def describe_reference(audio_path: str | None) -> str:
    if not audio_path:
        return NO_REF_HINT
    try:
        y, sr = load_audio(audio_path, sr=None)
        return validate_reference(y, sr).as_markdown()
    except Exception as e:  # noqa: BLE001
        return f"⚠️ This file could not be read as audio ({type(e).__name__}). Try a WAV or MP3."


def use_sample() -> str | None:
    return str(SAMPLE_REF) if SAMPLE_REF.exists() else None


def friendly_error(e: Exception) -> str:
    """Turn a library crash into a message that says what to do next."""
    msg = f"{type(e).__name__}: {e}"
    if "get_seq_length" in msg:
        return (
            "The speech model and the `transformers` library do not match. Run "
            "pip install \"transformers>=4.57,<5\" and restart the app."
        )
    if "out of memory" in msg.lower():
        return "The GPU ran out of memory. Use a shorter text (one or two sentences) and try again."
    if isinstance(e, (FileNotFoundError, OSError)) and "ffmpeg" in msg.lower():
        return "This audio format needs ffmpeg. Upload a WAV file instead."
    return f"Generation failed ({msg[:220]}). Check the server log for details."


def make_generate(backend):
    def generate(
        ref_path, text, language, denoise, strength, chime, spread, spread_strength,
        speaker, consent, progress=gr.Progress(),
    ):
        if not ref_path:
            raise gr.Error("Add a voice sample first: record yourself or upload a clip.")
        req = CloneRequest(
            reference_path=ref_path,
            text=text or "",
            language=language,
            speaker_label=speaker or "",
            consent_confirmed=bool(consent),
            denoise=bool(denoise),
            denoise_strength=float(strength),
            add_chime=bool(chime),
            add_spread_spectrum=bool(spread),
            spread_strength=float(spread_strength),
        )
        try:
            res = run_clone(req, backend, on_stage=lambda f, m: progress(f, desc=m))
        except (ConsentError, ValueError, BackendUnavailable) as e:
            raise gr.Error(str(e)) from e
        except Exception as e:  # noqa: BLE001  (model/library failure: log it, tell the user what to do)
            log.error("generation failed:\n%s", traceback.format_exc())
            raise gr.Error(friendly_error(e)) from e

        progress(0.95, desc="Drawing the comparison")
        fig = V.comparison_figure(
            res.reference_audio, res.reference_sr, res.voice_audio, res.sample_rate,
            "Original (cleaned reference)", "Generated (clone)",
            figsize=(9.0, 11.0),   # narrower canvas = larger text at the UI's column width
        )
        return (
            str(res.output_path),
            fig,
            features_rows(res.features_reference, res.features_output),
            K.status_html(backend=backend, res=res),
            res.provenance,
            [str(res.output_path), str(res.provenance_path)],
        )

    return generate


def analyze(file_a, file_b, with_pitch):
    if not file_a:
        raise gr.Error("Upload at least one audio file to analyze.")
    try:
        ya, sra = load_audio(file_a, sr=None)
        ya_n, sra_n = prepare_for_analysis(ya, sra)
        fa = extract_features(ya_n, sra_n, with_pitch=with_pitch)
        if file_b:
            yb, srb = load_audio(file_b, sr=None)
            yb_n, srb_n = prepare_for_analysis(yb, srb)
            fb = extract_features(yb_n, srb_n, with_pitch=with_pitch)
            fig = V.comparison_figure(ya, sra, yb, srb, Path(file_a).stem, Path(file_b).stem, with_pitch=with_pitch)
            return fig, features_rows(fa, fb), ["Feature", Path(file_a).stem, Path(file_b).stem, "Unit"]
        fig = V.analysis_figure(ya, sra, f"Analysis: {Path(file_a).stem}", with_pitch=with_pitch)
        return fig, features_rows(fa), ["Feature", Path(file_a).stem, "Unit"]
    except gr.Error:
        raise
    except Exception as e:  # noqa: BLE001
        log.error("analysis failed:\n%s", traceback.format_exc())
        raise gr.Error(f"Could not analyze this audio ({type(e).__name__}). Try a WAV or MP3 file.") from e


def analyze_ui(file_a, file_b, with_pitch):
    fig, rows, headers = analyze(file_a, file_b, with_pitch)
    return fig, gr.Dataframe(value=rows, headers=headers, interactive=False, wrap=True)


def verify(file):
    if not file:
        raise gr.Error("Upload an audio file to verify.")
    try:
        return W.verify_audio(file, key=W.get_watermark_key()).as_markdown()
    except Exception as e:  # noqa: BLE001
        log.error("verify failed:\n%s", traceback.format_exc())
        raise gr.Error(f"Could not read this file ({type(e).__name__}). Upload a WAV or MP3.") from e


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

SCROLL_TO_RESULT = "() => { document.getElementById('vc-result')?.scrollIntoView({behavior:'smooth', block:'start'}); }"


def build_app(backend) -> tuple[gr.Blocks, dict]:
    theme = K.build_theme()
    blocks_kwargs: dict = {"title": "Voice Cloning & Speech Synthesis Studio"}
    launch_kwargs: dict = {"allowed_paths": [str(C.OUTPUT_DIR), str(C.PROJECT_ROOT / "samples")]}
    if GRADIO_MAJOR >= 6:  # Gradio 6 moved theme/css to launch()
        launch_kwargs.update(theme=theme, css=K.CSS)
    else:
        blocks_kwargs.update(theme=theme, css=K.CSS)

    wf = K.waveform_options()
    audio_extra = {"waveform_options": wf} if wf is not None else {}

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(K.hero_html(), elem_classes="vc-flush")
        gr.HTML(K.backend_notice_html(backend), elem_classes="vc-flush")

        with gr.Tabs():
            # ------------------------------------------------------------ Studio
            with gr.Tab("Studio"):
                with gr.Row(equal_height=False):
                    # ---------------- inputs
                    with gr.Column(scale=5, min_width=260):
                        gr.HTML(K.panel_title("1", "Your voice", "Record or upload a short clip. Quiet room, one speaker, no music."),
                                elem_classes="vc-first vc-flush")
                        ref = gr.Audio(
                            label="Voice sample",
                            sources=["microphone", "upload"],
                            type="filepath",
                            **audio_extra,
                        )
                        ref_report = gr.Markdown(NO_REF_HINT, elem_classes="vc-ref")
                        if SAMPLE_REF.exists():
                            sample_btn = gr.Button("Try the bundled sample voice", size="sm", variant="secondary")

                        gr.HTML(K.panel_title("2", "What it should say", f"Up to {C.MAX_TEXT_CHARS} characters. One or two sentences works best."), elem_classes="vc-flush")
                        text = gr.Textbox(
                            label="Text",
                            lines=4,
                            max_lines=8,
                            max_length=C.MAX_TEXT_CHARS,
                            value=EXAMPLES["English"][0],
                            placeholder="Type anything you want the cloned voice to say.",
                        )
                        language = gr.Dropdown(LANG_CHOICES, value="en", label="Language of the text")
                        with gr.Row(elem_classes="vc-examples"):
                            gr.Markdown("Try an example:", elem_classes="vc-examples-label")
                            ex_btns = {name: gr.Button(name, size="sm", variant="secondary", min_width=90) for name in EXAMPLES}

                        gr.HTML(K.panel_title("3", "Confirm and generate", "Disclosure marks are added to every file. They are on by default and we recommend leaving them on."), elem_classes="vc-flush")
                        speaker = gr.Textbox(label="Whose voice is this?", placeholder="Your name, for the consent log")
                        with gr.Group(elem_classes="vc-consent"):
                            consent = gr.Checkbox(False, label=CONSENT_STATEMENT)
                        with gr.Accordion("Fine-tune clean-up and watermark", open=False):
                            denoise = gr.Checkbox(True, label="Reduce background noise in the sample")
                            strength = gr.Slider(0.0, 1.0, value=0.8, step=0.05, label="Noise-reduction strength")
                            chime = gr.Checkbox(True, label="Add an audible AI chime at the start and end")
                            spread = gr.Checkbox(True, label="Embed the inaudible watermark")
                            spread_strength = gr.Slider(
                                0.005, 0.05, value=0.02, step=0.005,
                                label="Watermark strength (higher is easier to detect, slightly more audible)",
                            )
                        go = gr.Button("Generate speech", variant="primary", size="lg")

                    # ---------------- results
                    with gr.Column(scale=6, min_width=260, elem_id="vc-result"):
                        gr.HTML(K.panel_title(None, "Result"), elem_classes="vc-first vc-flush")
                        status = gr.HTML(K.empty_state_html(), elem_classes="vc-flush")
                        with gr.Group(visible=False) as result_group:
                            out_audio = gr.Audio(label="Generated speech", type="filepath", interactive=False, elem_classes="vc-audio-out", **audio_extra)
                            with gr.Tabs():
                                with gr.Tab("Compare"):
                                    cmp_plot = gr.Plot(label="Side-by-side analysis", show_label=False, elem_classes="vc-plot")
                                with gr.Tab("Numbers"):
                                    metrics = gr.Dataframe(
                                        headers=["Feature", "Original", "Generated", "Unit"],
                                        interactive=False, wrap=True,
                                    )
                                with gr.Tab("Provenance"):
                                    prov = gr.JSON(label="Provenance record (also saved next to the WAV)")
                                with gr.Tab("Download"):
                                    files = gr.File(label="WAV and provenance file", file_count="multiple")

                ref.change(describe_reference, ref, ref_report, api_name="describe_reference", show_progress="hidden")
                if SAMPLE_REF.exists():
                    sample_btn.click(use_sample, None, ref, api_name=False)
                for name, btn in ex_btns.items():
                    btn.click(lambda n=name: EXAMPLES[n], None, [text, language], api_name=False)
                go.click(
                    make_generate(backend),
                    [ref, text, language, denoise, strength, chime, spread, spread_strength, speaker, consent],
                    [out_audio, cmp_plot, metrics, status, prov, files],
                    api_name="generate",
                    trigger_mode="once",
                ).success(lambda: gr.update(visible=True), None, result_group, api_name=False
                ).then(None, None, None, js=SCROLL_TO_RESULT, api_name=False)

            # ---------------------------------------------------------- Analyzer
            with gr.Tab("Analyzer"):
                gr.HTML(K.panel_title(None, "Look inside any recording",
                                      "Waveform, FFT spectrum, Mel-spectrogram and pitch. Add a second file to compare two voices on the same axes."),
                        elem_classes="vc-first vc-flush")
                with gr.Row():
                    a_file = gr.Audio(label="Audio A", type="filepath", sources=["upload", "microphone"], **audio_extra)
                    b_file = gr.Audio(label="Audio B (optional)", type="filepath", sources=["upload", "microphone"], **audio_extra)
                a_pitch = gr.Checkbox(True, label="Track pitch (slower, but shows the voice's melody)")
                a_go = gr.Button("Analyze", variant="primary")
                a_plot = gr.Plot(show_label=False, elem_classes="vc-plot")
                a_table = gr.Dataframe(interactive=False, wrap=True)
                a_go.click(analyze_ui, [a_file, b_file, a_pitch], [a_plot, a_table], api_name="analyze", trigger_mode="once")

            # ------------------------------------------------------------ Verify
            with gr.Tab("Verify"):
                gr.HTML(K.panel_title(None, "Was this audio made here?",
                                      "Checks a file for this studio's disclosure marks: WAV metadata, the provenance file's hash, and the inaudible watermark."),
                        elem_classes="vc-first vc-flush")
                v_file = gr.Audio(label="Audio to verify", type="filepath", sources=["upload"], **audio_extra)
                v_go = gr.Button("Verify", variant="primary")
                v_out = gr.Markdown(elem_classes="vc-verify")
                v_go.click(verify, v_file, v_out, api_name="verify", trigger_mode="once")

            # ------------------------------------------------------------- About
            with gr.Tab("About"):
                gr.Markdown(ABOUT_MD)

        demo.queue(default_concurrency_limit=1, max_size=16)  # one synthesis at a time (GPU memory)
    return demo, launch_kwargs


def _parse_auth(value: str | None):
    if not value:
        return None
    if ":" not in value:
        raise SystemExit("--auth must look like  username:password")
    user, _, pw = value.partition(":")
    return (user, pw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "xtts", "mock"], default="auto")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto-detect)")
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    ap.add_argument("--open", action="store_true", help="open the studio in your browser when it starts")
    ap.add_argument("--auth", default=os.environ.get("VCSTUDIO_AUTH"), help="require login, as username:password")
    ap.add_argument(
        "--accept-cpml", action="store_true",
        help="confirm you have read and accept the Coqui Public Model License (non-commercial) "
             "so the XTTS-v2 weights can be downloaded non-interactively",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    kwargs = {}
    if args.backend in ("auto", "xtts"):
        kwargs = {"device": args.device, "agree_to_license": args.accept_cpml}
    print(f"Loading backend '{args.backend}' ...")
    backend = get_backend(args.backend, **kwargs) if args.backend != "mock" else get_backend("mock")
    print(f"Backend ready: {backend.name} ({backend.model})")

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo, launch_kwargs = build_app(backend)
    auth = _parse_auth(args.auth)
    if auth:
        launch_kwargs["auth"] = auth
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=args.open, **launch_kwargs)


if __name__ == "__main__":
    main()
