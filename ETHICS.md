# Responsible use, safeguards and honest limits

Voice cloning can be used to impersonate people. This project makes the safe path the default path, and is honest about what that does and does not achieve.

## Rules for using this studio
1. Clone **only your own voice**, or a voice whose owner gave you **explicit permission**.
2. Never use output to deceive, impersonate, harass or defraud.
3. Do not strip the disclosure marks from generated audio.
4. XTTS-v2 weights are under the **Coqui Public Model License (non-commercial)**. No commercial use of XTTS output.

## What the studio enforces
| Safeguard | What it does | Where |
|---|---|---|
| Consent gate | Generation is refused unless the consent statement is ticked and a speaker name entered | `consent.py`, `pipeline.py` |
| Consent log | Append-only `outputs/consent_log.jsonl`: time, speaker label, SHA-256 of reference and of text. **No audio or text is stored** | `consent.py` |
| Text cap | 600 characters per request | `config.py` |
| Layer 1: audible chime | Two-tone jingle at start and end of every output | `watermark.py` |
| Layer 2: metadata | WAV tags (`title`, `comment`, `software`, `date`) plus `<file>.provenance.json` containing the audio SHA-256, model, consent ID | `watermark.py` |
| Layer 3: inaudible watermark | Key-dependent spread-spectrum pattern above 2 kHz, detected by correlation | `watermark.py` |
| Verify tab | Checks a file for layers 2 and 3 | `app.py` |

## Measured robustness of layer 3 (strength 0.02, 5 s synthetic voice, 24 kHz)
Detection threshold: z > 6. Unmarked audio scored z = -0.4; across wrong keys and unmarked audio the statistic stayed near N(0, 1).

| Treatment | z-score | Detected |
|---|---|---|
| Untouched | 113 | yes |
| Volume x0.25 | 113 | yes |
| Added noise (-30 dB) | 96 | yes |
| 16-bit WAV | 113 | yes |
| MP3 round trip (default encoder settings) | 101 | yes |
| Resample 24k to 16k to 24k | 72 | yes |
| **Trim 0.5 s from the start** | **0.4** | **no** |

## Honest limits: read this
* **None of this is tamper-proof.** Layer 1 can be cut out, layer 2 vanishes on re-encoding, and layer 3 fails on trimming/time-shifting (the detector needs the original alignment) and would likely not survive a determined attacker, speech-to-speech re-synthesis or heavy compression.
* The table above was measured on synthetic voices, so treat the figures as indicative.
* **A missing mark does not prove audio is human.** The Verify tab says so.
* The consent checkbox is a self-declaration. It creates an audit trail; it cannot verify identity.
* Anyone can run the open-source model without these safeguards. They protect honest users and demonstrate good practice; they are not a defence against a motivated bad actor.
* The watermark key lives in `.vcstudio/watermark.key` (git-ignored). Lose it and you can no longer verify your own files; leak it and others can forge or detect marks.
