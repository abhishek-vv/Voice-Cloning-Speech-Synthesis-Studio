"""End-to-end orchestration: the single function the UI and notebook call.

    check consent/text -> validate + clean reference -> synthesise
        -> chime -> spread-spectrum mark -> write WAV with metadata -> provenance sidecar
        -> analysis of original vs generated
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as C
from . import watermark as W
from .analyzer import AudioFeatures, extract_features, prepare_for_analysis
from .audio_io import (
    ReferenceReport,
    load_audio,
    sha256_file,
    sha256_text,
)
from .cloner import VoiceBackend
from .consent import check_request, log_consent
from .denoise import preprocess_reference


@dataclass
class CloneRequest:
    reference_path: str
    text: str
    language: str = "en"
    speaker_label: str = ""
    consent_confirmed: bool = False
    denoise: bool = True
    denoise_strength: float = 0.8
    add_chime: bool = True
    add_spread_spectrum: bool = True
    spread_strength: float = 0.02
    output_dir: Path = C.OUTPUT_DIR


@dataclass
class CloneResult:
    output_path: Path
    provenance_path: Path
    cleaned_reference_path: Path
    sample_rate: int
    audio: np.ndarray                    # final output: chimes + watermark (what is saved)
    voice_audio: np.ndarray              # the synthesised voice only, before any disclosure layer
    reference_audio: np.ndarray          # cleaned reference (analysis rate)
    reference_sr: int
    reference_report_before: ReferenceReport
    reference_report_after: ReferenceReport
    preprocess_steps: list[str]
    features_reference: AudioFeatures
    features_output: AudioFeatures
    provenance: dict
    timings: dict[str, float] = field(default_factory=dict)


def run_clone(
    req: CloneRequest,
    backend: VoiceBackend,
    with_features: bool = True,
    on_stage: Callable[[float, str], None] | None = None,
) -> CloneResult:
    """Run the whole pipeline. ``on_stage(fraction, message)`` is called between stages
    (the web UI uses it to drive its progress bar)."""
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    def stage(frac: float, msg: str) -> None:
        if on_stage:
            on_stage(frac, msg)

    # 1. gate -----------------------------------------------------------------
    stage(0.02, "Checking consent and inputs")
    check_request(req.consent_confirmed, req.speaker_label, req.text)
    if req.language not in C.XTTS_LANGUAGES:
        raise ValueError(f"Unsupported language: {req.language}")
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    # 2. reference ------------------------------------------------------------
    stage(0.08, "Cleaning the reference audio")
    t = time.perf_counter()
    clean_path = out_dir / f"ref_clean_{run_id}.wav"
    pre = preprocess_reference(
        req.reference_path,
        clean_path,
        denoise=req.denoise,
        strength=req.denoise_strength,
    )
    if not pre.report_before.ok:
        # hard failure only when far too short; the report carries the details
        raise ValueError("; ".join(pre.report_before.warnings))
    timings["preprocess_s"] = time.perf_counter() - t

    # 3. consent log (before synthesis, so even failed runs are recorded) -------------
    consent = log_consent(
        out_dir / "consent_log.jsonl",
        req.speaker_label,
        reference_sha256=sha256_file(req.reference_path),
        text_sha256=sha256_text(req.text),
        text_chars=len(req.text),
        language=req.language,
    )

    # 4. synthesis ------------------------------------------------------------
    stage(0.25, "Synthesising speech (the slow step)")
    t = time.perf_counter()
    y = backend.synthesize(req.text, [str(clean_path)], req.language)
    timings["synthesis_s"] = time.perf_counter() - t
    if y.size == 0:
        raise RuntimeError("The backend returned empty audio.")
    sr = backend.sample_rate
    y_voice = y.copy()  # keep the pure voice for analysis (chime tones would pollute pitch stats)

    # 5. disclosure layers ----------------------------------------------------
    stage(0.75, "Adding AI-disclosure watermark")
    t = time.perf_counter()
    key = W.get_watermark_key()
    if req.add_chime:
        y = W.add_audible_chime(y, sr, "both")
    if req.add_spread_spectrum:
        y = W.embed_spread_spectrum(y, sr, key, req.spread_strength)  # last: needs final alignment
    timings["watermark_s"] = time.perf_counter() - t

    # 6. write wav + provenance --------------------------------------------------
    out_path = out_dir / f"clone_{run_id}.wav"
    provenance = {
        "generator": C.GENERATOR_NAME,
        "model": backend.model,
        "backend": backend.name,
        "real_voice_cloning": bool(backend.is_real_cloning),
        "generated_utc": W.utc_now(),
        "consent_id": consent.id,
        "speaker_label": consent.speaker_label,
        "language": req.language,
        "text_sha256": consent.text_sha256,
        "text_chars": consent.text_chars,
        "reference_sha256": consent.reference_sha256,
        "sample_rate": sr,
        "disclosure": {
            "audible_chime": bool(req.add_chime),
            "spread_spectrum": bool(req.add_spread_spectrum),
            "spread_strength": req.spread_strength if req.add_spread_spectrum else None,
            "spread_band_hz": W.WM_BAND_HZ if req.add_spread_spectrum else None,
            "key_fingerprint": W.key_fingerprint(key) if req.add_spread_spectrum else None,
            "metadata_tags": True,
        },
        "preprocessing": {
            "steps": pre.steps,
            "snr_before_db": round(pre.report_before.est_snr_db, 1),
            "snr_after_db": round(pre.report_after.est_snr_db, 1),
        },
    }
    W.write_wav_with_metadata(out_path, y, sr, W.build_tags(provenance))
    prov_path = W.write_provenance_sidecar(out_path, provenance)

    # 7. analysis -------------------------------------------------------------
    stage(0.85, "Analysing original vs generated")
    t = time.perf_counter()
    ref_a, ref_sr = prepare_for_analysis(pre.audio, pre.sr)
    if with_features:
        # analyse the generated speech *without* the chimes so the numbers describe the voice
        f_ref = extract_features(ref_a, ref_sr)
        y_an, sr_an = prepare_for_analysis(y_voice, sr)
        f_out = extract_features(y_an, sr_an)
    else:
        f_ref = f_out = None  # type: ignore[assignment]
    timings["analysis_s"] = time.perf_counter() - t
    timings["total_s"] = time.perf_counter() - t0

    return CloneResult(
        output_path=out_path,
        provenance_path=prov_path,
        cleaned_reference_path=clean_path,
        sample_rate=sr,
        audio=y,
        voice_audio=y_voice,
        reference_audio=ref_a,
        reference_sr=ref_sr,
        reference_report_before=pre.report_before,
        reference_report_after=pre.report_after,
        preprocess_steps=pre.steps,
        features_reference=f_ref,
        features_output=f_out,
        provenance=provenance,
        timings=timings,
    )
