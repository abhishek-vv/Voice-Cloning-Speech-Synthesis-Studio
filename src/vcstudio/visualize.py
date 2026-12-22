"""Matplotlib figures: single-clip analysis sheet and side-by-side comparison.

All figures use the non-interactive ``Agg`` backend so they work on servers,
Colab and inside Gradio without a display.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from . import config as C
from .analyzer import (
    compute_average_spectrum,
    compute_mel_db,
    prepare_for_analysis,
    to_common_rate,
    track_pitch,
)

# Colour-blind-safe palette
BLUE = "#1f77b4"
ORANGE = "#e8730c"
GREY = "#6b7280"
INK = "#111827"
MEL_CMAP = "magma"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


# --------------------------------------------------------------------------
# Individual panels
# --------------------------------------------------------------------------


def plot_waveform(ax, y: np.ndarray, sr: int, color: str = BLUE, title: str = "Waveform") -> None:
    t = np.arange(len(y)) / sr
    # draw an envelope (min/max per bucket) so long clips stay fast and crisp
    buckets = min(len(y), 4000)
    edges = np.linspace(0, len(y), buckets + 1, dtype=int)
    lo = np.array([y[a:b].min() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
    hi = np.array([y[a:b].max() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
    tt = t[edges[:-1].clip(0, len(t) - 1)]
    ax.fill_between(tt, lo, hi, color=color, linewidth=0)
    ax.set_xlim(0, len(y) / sr)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)


def plot_spectrum(
    ax,
    y: np.ndarray,
    sr: int,
    color: str = BLUE,
    title: str = "Average spectrum (FFT)",
    cfg: C.AnalysisConfig = C.ANALYSIS,
) -> None:
    freqs, db = compute_average_spectrum(y, sr, cfg)
    ax.plot(freqs, db, color=color, linewidth=1.1)
    ax.set_xlim(0, min(cfg.fmax, sr / 2))
    ax.set_ylim(-90, 3)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)


def plot_mel(
    fig: Figure,
    ax,
    y: np.ndarray,
    sr: int,
    title: str = "Mel-spectrogram",
    colorbar: bool = True,
    cfg: C.AnalysisConfig = C.ANALYSIS,
):
    mel_db = compute_mel_db(y, sr, cfg)
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=cfg.hop_length,
        x_axis="time",
        y_axis="mel",
        fmin=cfg.fmin,
        fmax=min(cfg.fmax, sr / 2),
        cmap=MEL_CMAP,
        vmin=-cfg.top_db,
        vmax=0,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, Mel scale)")
    ax.grid(False)
    if colorbar:
        cb = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
        cb.outline.set_visible(False)
    return img


def plot_pitch(
    ax,
    y: np.ndarray,
    sr: int,
    color: str = BLUE,
    title: str = "Pitch contour (f0)",
    cfg: C.AnalysisConfig = C.ANALYSIS,
) -> float:
    """Plot f0 and return the median pitch in Hz (NaN if no voiced frames)."""
    times, f0, _ = track_pitch(y, sr, cfg)
    ax.plot(times, f0, ".", color=color, markersize=3)
    med = float(np.nanmedian(f0)) if np.any(~np.isnan(f0)) else float("nan")
    if not np.isnan(med):
        ax.axhline(med, color=GREY, linestyle="--", linewidth=1)
        ax.text(
            0.99, 0.95, f"median {med:.0f} Hz", transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GREY, alpha=0.9),
        )
    ax.set_xlim(0, len(y) / sr)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch (Hz)")
    ax.set_title(title)
    return med


# --------------------------------------------------------------------------
# Composite figures
# --------------------------------------------------------------------------


def analysis_figure(
    y: np.ndarray,
    sr: int,
    title: str = "Audio analysis",
    with_pitch: bool = True,
    cfg: C.AnalysisConfig = C.ANALYSIS,
) -> Figure:
    """2x2 analysis sheet: waveform, FFT spectrum, Mel-spectrogram, pitch."""
    y, sr = prepare_for_analysis(y, sr, cfg.sr)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), constrained_layout=True)
    plot_waveform(axes[0, 0], y, sr)
    plot_spectrum(axes[0, 1], y, sr, cfg=cfg)
    plot_mel(fig, axes[1, 0], y, sr, cfg=cfg)
    if with_pitch:
        plot_pitch(axes[1, 1], y, sr, cfg=cfg)
    else:
        axes[1, 1].axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    return fig


def mel_figure(
    y: np.ndarray, sr: int, title: str = "Mel-spectrogram", cfg: C.AnalysisConfig = C.ANALYSIS
) -> Figure:
    """Single large Mel-spectrogram (the Week 1 milestone output)."""
    y, sr = prepare_for_analysis(y, sr, cfg.sr)
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    plot_mel(fig, ax, y, sr, title=title, cfg=cfg)
    return fig


def comparison_figure(
    y_a: np.ndarray,
    sr_a: int,
    y_b: np.ndarray,
    sr_b: int,
    label_a: str = "Original (reference)",
    label_b: str = "Generated (clone)",
    with_pitch: bool = True,
    cfg: C.AnalysisConfig = C.ANALYSIS,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Side-by-side comparison. Both columns share frequency/dB scales so
    differences in pitch, timbre and noise are directly comparable."""
    y_a, sr_a = prepare_for_analysis(y_a, sr_a, cfg.sr)
    y_b, sr_b = prepare_for_analysis(y_b, sr_b, cfg.sr)
    y_a, y_b, sr = to_common_rate(y_a, sr_a, y_b, sr_b, cfg.sr)

    rows = 4 if with_pitch else 3
    fig, axes = plt.subplots(rows, 2, figsize=figsize or (13, 3.0 * rows), constrained_layout=True)

    for col, (y, label, color) in enumerate(((y_a, label_a, BLUE), (y_b, label_b, ORANGE))):
        plot_waveform(axes[0, col], y, sr, color, f"{label}: waveform")
        plot_spectrum(axes[1, col], y, sr, color, f"{label}: average spectrum", cfg)
        plot_mel(fig, axes[2, col], y, sr, f"{label}: Mel-spectrogram", cfg=cfg)
        if with_pitch:
            plot_pitch(axes[3, col], y, sr, color, f"{label}: pitch contour", cfg)

    # same time axis length on both sides is NOT forced (durations differ),
    # but pitch/spectrum y-limits are matched for a fair visual comparison
    if with_pitch:
        lim = (min(axes[3, 0].get_ylim()[0], axes[3, 1].get_ylim()[0]),
               max(axes[3, 0].get_ylim()[1], axes[3, 1].get_ylim()[1]))
        axes[3, 0].set_ylim(lim)
        axes[3, 1].set_ylim(lim)
    fig.suptitle("Original vs generated voice", fontsize=14, fontweight="bold")
    return fig


def save_figure(fig: Figure, path, dpi: int = 150) -> str:
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return str(path)
