"""Consent gate, consent log and input guards (Week 4: responsible AI).

Voice cloning can be misused for impersonation and fraud. This module makes the
safe path the *only* path in the studio:

* synthesis is refused unless the user ticks the consent statement,
* every generation is appended to a local, hash-based consent log
  (no raw audio and no raw text is stored, only SHA-256 fingerprints),
* text length is capped.

A software gate cannot stop a determined bad actor (see ETHICS.md for the honest
limits), but it creates an audit trail and makes misuse a deliberate act.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config as C

CONSENT_STATEMENT = (
    "I confirm that the voice in the reference audio is my own, or that I have the "
    "speaker's explicit permission to clone it. I will not use the generated audio "
    "to deceive, impersonate, harass or defraud anyone, and I will not remove the "
    "AI-generated disclosure from it."
)


class ConsentError(ValueError):
    """Raised when synthesis is requested without valid consent / input."""


@dataclass
class ConsentRecord:
    id: str
    timestamp_utc: str
    speaker_label: str
    reference_sha256: str
    text_sha256: str
    text_chars: int
    language: str
    statement: str = CONSENT_STATEMENT


def check_request(consent_confirmed: bool, speaker_label: str, text: str) -> None:
    """Validate a synthesis request; raise :class:`ConsentError` if it must be refused."""
    if not consent_confirmed:
        raise ConsentError(
            "Consent is required. Tick the consent box to confirm you own this voice "
            "or have the speaker's permission."
        )
    if not speaker_label or not speaker_label.strip():
        raise ConsentError("Please enter the speaker's name (or your own) for the consent log.")
    if not text or not text.strip():
        raise ConsentError("Please type the text you want the voice to say.")
    if len(text) > C.MAX_TEXT_CHARS:
        raise ConsentError(
            f"Text is {len(text)} characters; the limit is {C.MAX_TEXT_CHARS}. "
            "Split it into shorter passages."
        )


def log_consent(
    log_path: str | Path,
    speaker_label: str,
    reference_sha256: str,
    text_sha256: str,
    text_chars: int,
    language: str,
) -> ConsentRecord:
    """Append one JSON line to the consent log and return the record."""
    rec = ConsentRecord(
        id=uuid.uuid4().hex[:12],
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        speaker_label=speaker_label.strip(),
        reference_sha256=reference_sha256,
        text_sha256=text_sha256,
        text_chars=text_chars,
        language=language,
    )
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return rec
