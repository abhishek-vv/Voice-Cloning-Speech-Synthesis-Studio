"""Command-line audio analyzer (Week 1 deliverable).

Examples
--------
    python analyze_audio.py samples/voice_a_low.wav
    python analyze_audio.py me.wav --compare friend.wav --out results/
    python analyze_audio.py me.wav --mel-only --save-npy
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import config as C
from .analyzer import (
    FEATURE_TABLE,
    compute_mel_db,
    extract_features,
    prepare_for_analysis,
)
from .audio_io import load_audio
from . import visualize as V


def _print_table(names: list[str], feats) -> None:
    label_w = max(len(lbl) for _, lbl, _ in FEATURE_TABLE) + 2
    col_w = max(14, *(len(n) for n in names)) + 2
    print(" " * label_w + "".join(n.ljust(col_w) for n in names))
    print("-" * (label_w + col_w * len(names) + 6))
    for key, label, unit in FEATURE_TABLE:
        cells = []
        for f in feats:
            v = getattr(f, key)
            cells.append("n/a" if (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}")
        print(f"{label:<{label_w}}" + "".join(c.ljust(col_w) for c in cells) + unit)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="analyze_audio",
        description="Plot the waveform, FFT spectrum, Mel-spectrogram and pitch of a .wav file.",
    )
    p.add_argument("audio", help="path to a .wav / .flac / .mp3 file")
    p.add_argument("--compare", metavar="AUDIO2", help="second file to compare side by side")
    p.add_argument("--out", default="analysis_output", help="output folder (default: analysis_output)")
    p.add_argument("--n-mels", type=int, default=C.ANALYSIS.n_mels, help="number of Mel bands (default 128)")
    p.add_argument("--n-fft", type=int, default=C.ANALYSIS.n_fft, help="FFT window size (default 2048)")
    p.add_argument("--hop", type=int, default=C.ANALYSIS.hop_length, help="hop length (default 512)")
    p.add_argument("--mel-only", action="store_true", help="only write the Mel-spectrogram (Week 1 milestone)")
    p.add_argument("--no-pitch", action="store_true", help="skip pitch tracking (faster)")
    p.add_argument("--save-npy", action="store_true", help="also save the Mel-spectrogram matrix as .npy")
    p.add_argument("--dpi", type=int, default=150)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # let the user tweak the DSP parameters from the command line
    cfg = replace(C.ANALYSIS, n_mels=args.n_mels, n_fft=args.n_fft, hop_length=args.hop)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = [Path(args.audio)] + ([Path(args.compare)] if args.compare else [])
    for p in paths:
        if not p.exists():
            print(f"error: file not found: {p}", file=sys.stderr)
            return 2

    clips = []
    for p in paths:
        y, sr = load_audio(p)  # native rate, mono
        print(f"loaded {p.name}: {len(y) / sr:.2f} s @ {sr} Hz ({len(y)} samples)")
        clips.append((p, y, sr))

    written: list[str] = []

    for p, y, sr in clips:
        stem = p.stem
        yy, ssr = prepare_for_analysis(y, sr, cfg.sr)
        mel = compute_mel_db(yy, ssr, cfg)
        print(f"  Mel-spectrogram of {stem}: shape {mel.shape} = ({cfg.n_mels} bands x {mel.shape[1]} frames)")
        written.append(V.save_figure(V.mel_figure(y, sr, f"Mel-spectrogram: {stem}", cfg), out / f"{stem}_mel.png", args.dpi))
        if args.save_npy:
            np.save(out / f"{stem}_mel.npy", mel)
            written.append(str(out / f"{stem}_mel.npy"))
        if not args.mel_only:
            written.append(
                V.save_figure(
                    V.analysis_figure(y, sr, f"Analysis: {stem}", with_pitch=not args.no_pitch, cfg=cfg),
                    out / f"{stem}_analysis.png",
                    args.dpi,
                )
            )

    if len(clips) == 2 and not args.mel_only:
        (pa, ya, sa), (pb, yb, sb) = clips
        written.append(
            V.save_figure(
                V.comparison_figure(ya, sa, yb, sb, pa.stem, pb.stem, with_pitch=not args.no_pitch, cfg=cfg),
                out / f"compare_{pa.stem}_vs_{pb.stem}.png",
                args.dpi,
            )
        )

    if not args.mel_only:
        print()
        feats = [extract_features(*prepare_for_analysis(y, sr, cfg.sr), cfg, with_pitch=not args.no_pitch) for _, y, sr in clips]
        _print_table([p.stem for p, _, _ in clips], feats)

    print("\nwrote:")
    for w in written:
        print("  ", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
