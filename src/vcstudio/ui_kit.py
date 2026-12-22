"""Visual layer of the web studio: theme, CSS, and the HTML snippets.

Design idea: the product is about *seeing* sound, so the identity is borrowed from
the spectrogram colour scale (deep indigo -> magenta -> amber). The one bold
element is a real rendered Mel-spectrogram in the hero with a playhead that sweeps
once on load. Everything else is deliberately quiet: flat sections, hairlines,
one accent colour for actions, amber only for progress.

Fonts: Syne (headings) + IBM Plex Sans (body, tables), loaded from Google Fonts.
Without internet the UI falls back to system fonts and stays fully usable.
"""

from __future__ import annotations

import base64
import html
import io
from functools import lru_cache

import gradio as gr

# --------------------------------------------------------------------------
# Theme (Gradio design tokens)
# --------------------------------------------------------------------------

MAGENTA = gr.themes.Color(
    c50="#fcf0f7", c100="#f9dcec", c200="#f2b8d7", c300="#e88ebf", c400="#d963a2",
    c500="#c24287", c600="#a8317a", c700="#8a2764", c800="#6c1f4f", c900="#511839", c950="#310e22",
    name="magenta",
)
LAVENDER = gr.themes.Color(
    c50="#f7f6fb", c100="#eeedf5", c200="#e0deec", c300="#c9c6dc", c400="#9c98b8",
    c500="#6f6b8d", c600="#55516f", c700="#403c58", c800="#2a2742", c900="#1b1832", c950="#110f22",
    name="lavender",
)


def build_theme() -> gr.themes.Base:
    theme = gr.themes.Base(
        primary_hue=MAGENTA,
        neutral_hue=LAVENDER,
        font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
    )
    return theme.set(
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
        button_primary_text_color="white",
        button_primary_border_color="*primary_600",
        button_large_radius="*radius_md",
        block_shadow="none",
        block_border_width="1px",
        block_label_background_fill="transparent",
        block_label_text_weight="600",
        input_border_color_focus="*primary_500",
        slider_color="*primary_600",
        checkbox_background_color_selected="*primary_600",
        checkbox_border_color_selected="*primary_600",
    )


def waveform_options():
    """Audio waveform colours (magenta played / muted unplayed). Safe on old Gradio."""
    try:
        return gr.WaveformOptions(waveform_color="#c9c6dc", waveform_progress_color="#a8317a", show_recording_waveform=True)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# Hero spectrogram (rendered once, embedded as a data URI)
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def hero_spectrogram_uri() -> str:
    """A real Mel-spectrogram of a synthetic voice, drawn edge-to-edge in 'magma'."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        from .analyzer import compute_mel_db
        from .synth import synth_voice

        sr = 22050
        y = synth_voice(7.0, sr, f0=150, formant_scale=1.06, syllable_rate=3.2, vibrato_cents=40, intonation=0.12, seed=11)
        mel = compute_mel_db(y, sr)[:84][::-1]  # keep the lower ~65% of bands (where speech energy is); low frequencies at the bottom
        fig = plt.figure(figsize=(8, 3.5), dpi=130)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(mel, aspect="auto", cmap="magma", vmin=-70, vmax=0, interpolation="bilinear")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001  (the hero must never take the app down)
        return ""


# --------------------------------------------------------------------------
# HTML snippets
# --------------------------------------------------------------------------


def hero_html() -> str:
    uri = hero_spectrogram_uri()
    img = f'<img src="{uri}" alt="Mel-spectrogram of a voice: bright horizontal stripes are the voice\'s harmonics">' if uri else ""
    return f"""
<section class="vc-hero">
  <div class="vc-hero-copy">
    <h1>Voice Cloning &amp; Speech Synthesis Studio</h1>
    <p class="vc-lede">Give it a few seconds of a voice, type anything, hear it spoken, then see exactly what changed.</p>
    <ol class="vc-steps">
      <li><span>1</span><div><b>Record</b> 5 to 15 seconds of clean speech</div></li>
      <li><span>2</span><div><b>Write</b> what the voice should say</div></li>
      <li><span>3</span><div><b>Compare</b> the original and the clone</div></li>
    </ol>
  </div>
  <figure class="vc-hero-spec">
    {img}
    <i class="vc-playhead" aria-hidden="true"></i>
    <figcaption>Mel-spectrogram of the bundled sample voice. Pitch and timbre, as the model sees them.</figcaption>
  </figure>
</section>"""


def backend_notice_html(backend) -> str:
    if backend.is_real_cloning:
        dev = getattr(backend, "device", "")
        cpu = str(dev).startswith("cpu")
        kind = "warn" if cpu else "ok"
        extra = (
            " Running on CPU: one sentence can take minutes. Use a GPU for a smooth demo."
            if cpu
            else ""
        )
        return (
            f'<div class="vc-notice {kind}" role="status"><b>Real cloning is on.</b> '
            f"Model {html.escape(backend.model.split('/')[-1])} on {html.escape(str(dev) or 'this machine')}.{extra}</div>"
        )
    return (
        '<div class="vc-notice warn" role="status"><b>Demo mode.</b> The XTTS-v2 model is not loaded, so the '
        "generated audio is a robotic stand-in that only copies the pitch. It is useful for trying the interface, "
        "the analysis and the watermarking. Real cloning needs a GPU: open the Colab notebook.</div>"
    )


def panel_title(step: str | None, title: str, hint: str = "") -> str:
    badge = f'<span class="vc-badge">{step}</span>' if step else ""
    hint_html = f'<p class="vc-hint">{hint}</p>' if hint else ""
    return f'<div class="vc-panel-head"><h2>{badge}{html.escape(title)}</h2>{hint_html}</div>'


def empty_state_html() -> str:
    bars = "".join(f'<i style="--h:{h}%;--d:{i * 0.09:.2f}s"></i>' for i, h in enumerate([30, 55, 80, 45, 95, 60, 35, 75, 50, 85, 40, 65, 25, 70, 45]))
    return f"""
<div class="vc-empty">
  <div class="vc-bars" aria-hidden="true">{bars}</div>
  <h3>Your result will appear here</h3>
  <p>Add a voice sample, write a sentence, confirm consent, then press <b>Generate speech</b>.
  You will get the audio, a side-by-side comparison and a provenance record.</p>
</div>"""


def status_html(*, backend, res) -> str:
    snr_b, snr_a = res.reference_report_before.est_snr_db, res.reference_report_after.est_snr_db
    fmt = lambda v: "over 50" if v > 50 else f"{v:.0f}"  # noqa: E731
    chips = [
        f"{backend.name} · {getattr(backend, 'device', 'cpu') if backend.is_real_cloning else 'demo'}",
        f"{res.sample_rate / 1000:.0f} kHz",
        f"{res.timings['total_s']:.1f} s total",
        f"synthesis {res.timings['synthesis_s']:.1f} s",
        f"reference SNR {fmt(snr_b)} → {fmt(snr_a)} dB",
    ]
    chips_html = "".join(f'<span class="vc-chip">{html.escape(c)}</span>' for c in chips)
    warn = ""
    if not backend.is_real_cloning:
        warn = (
            '<p class="vc-note warn"><b>This output is NOT a cloned voice.</b> '
            "It is the demo stand-in. Install XTTS-v2 on a GPU for real cloning.</p>"
        )
    steps = "".join(f"<li>{html.escape(s)}</li>" for s in res.preprocess_steps)
    return (
        f'<div class="vc-status"><p class="vc-done">Done. Your audio is ready.</p>{warn}'
        f'<div class="vc-chips">{chips_html}</div>'
        f"<details><summary>What happened to the reference clip</summary><ol>{steps}</ol></details></div>"
    )


# --------------------------------------------------------------------------
# CSS
# --------------------------------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&display=swap');

.gradio-container {
  --vc-ink:#15122b; --vc-paper:#f6f5fa; --vc-line:#e0deec; --vc-muted:#6f6b8d;
  --vc-accent:#a8317a; --vc-amber:#f7b32b;
  --vc-ok-bg:#e6f4f1; --vc-ok-fg:#0b5c52; --vc-warn-bg:#fff4dc; --vc-warn-fg:#6b4a00;
  --vc-head:'Syne', ui-sans-serif, system-ui, sans-serif;
  max-width: 1200px !important; margin-inline:auto; padding-inline: clamp(12px, 3vw, 24px) !important;
}
.dark .gradio-container {
  --vc-ink:#ecebf7; --vc-paper:#0f0d1e; --vc-line:#2a2742; --vc-muted:#a4a0c0;
  --vc-accent:#e57ab6; --vc-ok-bg:#0f2e2a; --vc-ok-fg:#8fe0d1; --vc-warn-bg:#33270a; --vc-warn-fg:#f5d489;
}

/* safety net: whatever a Gradio version does internally, the page itself never scrolls sideways */
html, body { overflow-x: clip; max-width: 100%; }
.gradio-container { overflow-x: clip; }

/* Gradio adds 32px to .main and 12px inside every HTML block; trim both so phones keep their width */
.gradio-container > .main, .gradio-container main.fillable, .gradio-container .main.fillable { padding-inline: 0 !important; }
.gradio-container .vc-flush .html-container, .gradio-container .vc-flush .prose { padding-inline: 0 !important; }

/* tab bars must never set the page width (Gradio 5 does not collapse them on phones) */
.gradio-container .tabs, .gradio-container .tabitem, .gradio-container .tab-wrapper, .gradio-container .tab-container { min-width: 0 !important; max-width: 100% !important; }
.gradio-container .tab-wrapper { overflow-x: auto; scrollbar-width: none; contain: inline-size; }
/* a Group/styler wraps the result and would grow to the tab bar's natural width */
.gradio-container .gr-group, .gradio-container .styler { min-width: 0 !important; max-width: 100% !important; }
.gradio-container .tab-wrapper::-webkit-scrollbar { display: none; }

/* ---------- hero ---------- */
.vc-hero { display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: 28px 36px; align-items:center; padding: 28px 0 8px; }
.vc-hero h1 { font-family:var(--vc-head); font-weight:800; font-size:clamp(1.9rem, 4vw, 3.2rem); line-height:1.04; letter-spacing:-0.02em; margin:0 0 14px; color:var(--vc-ink); }
.vc-lede { font-size:1.12rem; line-height:1.5; color:var(--vc-muted); max-width:34em; margin:0 0 22px; }
.vc-steps { list-style:none; margin:0; padding:0; display:grid; gap:10px; }
.vc-steps li { display:flex; gap:12px; align-items:center; color:var(--vc-ink); }
.vc-steps li span { flex:none; width:28px; height:28px; border-radius:50%; display:grid; place-items:center;
  font-family:var(--vc-head); font-weight:700; font-size:.9rem; background:var(--vc-accent); color:#fff; }
.dark .vc-steps li span { color:#15122b; }
.vc-hero-spec { position:relative; margin:0; border-radius:16px; overflow:hidden; background:#0d0221; aspect-ratio: 16 / 8; }
.vc-hero-spec img { width:100%; height:100%; object-fit:cover; display:block; }
.vc-hero-spec figcaption { position:absolute; left:0; right:0; bottom:0; padding:22px 16px 10px; font-size:.8rem; line-height:1.35;
  color:#f1eefc; background:linear-gradient(to top, rgba(13,2,33,.88), rgba(13,2,33,0)); }
.vc-playhead { position:absolute; top:0; bottom:0; left:0; width:2px; background:#fff; box-shadow:0 0 14px 3px rgba(247,179,43,.75); opacity:0;
  animation: vc-sweep 2.8s cubic-bezier(.45,.05,.3,1) .5s 1 both; }
@keyframes vc-sweep { 0%{left:0;opacity:1} 92%{left:calc(100% - 2px);opacity:1} 100%{left:calc(100% - 2px);opacity:0} }

/* ---------- notice ---------- */
.vc-notice { margin: 18px 0 6px; padding: 11px 14px; border-radius:10px; font-size:.95rem; line-height:1.45; border:1px solid transparent; }
.vc-notice.ok   { background:var(--vc-ok-bg);   color:var(--vc-ok-fg);   border-color:color-mix(in srgb, var(--vc-ok-fg) 25%, transparent); }
.vc-notice.warn { background:var(--vc-warn-bg); color:var(--vc-warn-fg); border-color:color-mix(in srgb, var(--vc-warn-fg) 25%, transparent); }

/* ---------- sections ---------- */
.vc-panel-head { margin: 26px 0 8px; padding-top: 18px; border-top: 1px solid var(--vc-line); }
.vc-panel-head h2 { font-family:var(--vc-head); font-weight:700; font-size:1.3rem; letter-spacing:-0.01em; margin:0; color:var(--vc-ink); display:flex; align-items:center; gap:10px; }
.vc-badge { width:26px; height:26px; border-radius:50%; display:inline-grid; place-items:center; font-size:.85rem; background:var(--vc-accent); color:#fff; }
.dark .vc-badge { color:#15122b; }
.vc-hint { margin:6px 0 0; color:var(--vc-muted); font-size:.95rem; line-height:1.45; max-width:42em; }
.vc-first .vc-panel-head { border-top:none; margin-top:12px; padding-top:0; }

.vc-ref ul { padding-left: 1.1rem; margin: 6px 0 0; }
.vc-ref li { margin: 2px 0; }
.vc-examples { gap: 8px !important; flex-wrap: wrap; align-items:center; }
.vc-examples-label { color:var(--vc-muted); font-size:.92rem; margin:0; align-self:center; }

.vc-consent { border:1px solid var(--vc-line); border-radius:10px; padding:10px 12px; background: color-mix(in srgb, var(--vc-accent) 6%, transparent); }
.vc-consent label, .vc-consent span { line-height:1.5 !important; }
.vc-consent input[type=checkbox] { border:2px solid var(--vc-accent) !important; }

/* ---------- result ---------- */
.vc-empty { text-align:center; padding: 56px 24px; border:1px dashed var(--vc-line); border-radius:14px; }
.vc-empty h3 { font-family:var(--vc-head); font-size:1.25rem; margin:14px 0 6px; color:var(--vc-ink); }
.vc-empty p { color:var(--vc-muted); max-width:30em; margin:0 auto; line-height:1.5; }
.vc-bars { display:flex; gap:5px; align-items:center; justify-content:center; height:54px; }
.vc-bars i { width:5px; height:var(--h); border-radius:3px; background:linear-gradient(to top, var(--vc-accent), var(--vc-amber)); opacity:.85; transform-origin:center;
  animation: vc-pulse 1.8s ease-in-out infinite; animation-delay: var(--d); }
@keyframes vc-pulse { 0%,100%{transform:scaleY(1)} 50%{transform:scaleY(.55)} }
.vc-status { padding: 4px 2px 2px; }
.vc-done { font-family:var(--vc-head); font-weight:700; font-size:1.15rem; margin:0 0 8px; color:var(--vc-ink); }
.vc-note { margin:0 0 10px; padding:9px 12px; border-radius:9px; font-size:.93rem; line-height:1.45; }
.vc-note.warn { background:var(--vc-warn-bg); color:var(--vc-warn-fg); }
.vc-chips { display:flex; flex-wrap:wrap; gap:6px; margin: 4px 0 10px; }
.vc-chip { padding: 3px 10px; border-radius:999px; font-size:.82rem; border:1px solid var(--vc-line); color:var(--vc-muted); font-variant-numeric: tabular-nums; }
.vc-status details { color:var(--vc-muted); font-size:.92rem; }
.vc-status summary { cursor:pointer; padding:4px 0; }
.vc-status ol { margin:6px 0 0; padding-left:1.2rem; line-height:1.55; }

/* read-only audio blocks get a heavy 3px frame from Gradio; keep it as quiet as the inputs */
.gradio-container .vc-audio-out { border: 1px solid var(--vc-line) !important; }

/* comparison plots: keep text legible on phones by letting the figure scroll sideways inside its own box */
.gradio-container .vc-plot { overflow-x: auto !important; max-width: 100% !important; min-width: 0 !important; contain: inline-size; }
.gradio-container .vc-plot img, .gradio-container .vc-plot svg, .gradio-container .vc-plot canvas { min-width: 600px; margin-left: 0 !important; }
/* centred flex parents would clip the left edge of a too-wide figure and make it unreachable */
.gradio-container .vc-plot div { justify-content: flex-start !important; align-items: flex-start !important; }

/* tables and verify output */
.gradio-container table { font-variant-numeric: tabular-nums; }
.vc-verify { border:1px solid var(--vc-line); border-radius:12px; padding: 4px 16px; }

/* ---------- focus + motion + small screens ---------- */
.gradio-container :focus-visible { outline:3px solid color-mix(in srgb, var(--vc-accent) 70%, white); outline-offset:2px; }
@media (prefers-reduced-motion: reduce) { .vc-playhead{display:none} .vc-bars i{animation:none} html{scroll-behavior:auto} }
"""
