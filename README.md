# 🎙️ Voice Cloning & Speech Synthesis Studio

Clone a voice from a 5-15 second sample, make it say any text, and **see** what changed with side-by-side waveforms, spectra, Mel-spectrograms and pitch contours. Includes noise clean-up and a three-layer AI-disclosure system.

![Studio](docs/images/ui_studio_result.png)

<p><img src="docs/images/ui_studio_dark.png" width="48%"> <img src="docs/images/ui_mobile_result.png" width="22%"></p>

## Tech stack
| Layer | Tool and version | Used for |
|---|---|---|
| Language | Python 3.13 (3.10+ supported) | everything |
| Audio DSP | **librosa 1.0.1** | STFT, Mel filter bank, pYIN pitch tracking, spectral features, resampling |
| | **NumPy 2.5**, **SciPy 1.18** | arrays; Butterworth filters, resonators (`lfilter`), `uniform_filter1d` |
| | **soundfile 0.14** (libsndfile) | WAV read/write, RIFF metadata tags |
| Noise reduction | **noisereduce 3.0.3** | spectral gating |
| Plots | **Matplotlib 3.11** (Agg backend) | analysis and comparison figures |
| Voice cloning | **Coqui XTTS-v2** via the **`coqui-tts`** package + PyTorch | zero-shot cloning, 17 languages incl. Hindi |
| Web UI | **Gradio 5.50 and 6.33** (both tested) | Studio / Analyzer / Verify tabs, mic recording, progress bar |
| Tests | **pytest 9.1**, **gradio_client 2.7** | unit tests and real HTTP API tests |
| Screenshots | Playwright (Chromium) | README images |

## How to run it, step by step

### A. On Google Colab (recommended: real cloning, works on any PC, nothing to install locally)
1. Unzip the project. You need the file `notebooks/Launch_Studio_Colab.ipynb`, and later the project zip itself.
2. Go to <https://colab.research.google.com> and choose **File ▸ Upload notebook**. Pick `Launch_Studio_Colab.ipynb`.
3. **Runtime ▸ Change runtime type ▸ T4 GPU ▸ Save.**
4. In the first code cell (Settings) set `ACCEPT_LICENSE = True`. This confirms you have read the non-commercial XTTS licence (<https://coqui.ai/cpml>). Optionally set `LOGIN = "name:password"` so the public link asks for a login. `REPO_URL` already points to the GitHub repo, so the notebook clones the code itself (set it to `""` to upload the project zip instead). Keep `USE_DRIVE = False` unless you know you want it.
5. **Runtime ▸ Run all.**
   * If the install cell asks you to restart, choose **Runtime ▸ Restart session** once, then run all again.
   * The red "dependency resolver" lines after the install are warnings about Colab's own preinstalled packages; ignore them.
   * The "get the code" cell clones the repo (or asks for the zip if `REPO_URL` is empty).
   * The "Model" cell downloads XTTS-v2 (1.9 GB) with a progress bar, usually 1-3 minutes.
6. The last cell prints its progress live and, after the model loads (about a minute), a line `Running on public URL: https://….gradio.live`. Open it. The cell's spinner stays on while the app runs: that is normal.
7. In the **Studio** tab: add 5-15 s of clean speech (or press *Try the bundled sample voice*), type the text, enter your name, tick the consent box, press **Generate speech**, then open the **Compare** tab.
8. The link works only while the last cell runs. For the next session repeat steps 2-7.

### B. On your own computer (demo, or real cloning if you have an NVIDIA GPU)
```bash
python run.py              # installs missing packages, starts the demo studio, opens the browser
python run.py --real       # real XTTS-v2 cloning (needs an NVIDIA GPU; downloads ~2 GB)
```
Windows: double-click `run_windows.bat`. Linux/macOS: `./run.sh`.

**Managed Windows PCs (school/work).** If you see *"An Application Control policy has blocked this file"* for `pip.exe` or for SciPy/numba DLLs, your IT policy forbids running those programs. The project cannot run on that PC. Use Colab (A), another computer, or ask your IT administrator to allow Python packages. Do not try to bypass the policy.

### C. Always-on hosting
See `docs/HOSTING.md` (Hugging Face Spaces, GPU servers, and why Vercel cannot host the model).

## Developer quick start
```bash
git clone https://github.com/abhishek-vv/Voice-Cloning-Speech-Synthesis-Studio.git && cd Voice-Cloning-Speech-Synthesis-Studio
pip install -r requirements.txt          # if pip.exe is blocked: python -m pip install -r requirements.txt

python scripts/make_sample_audio.py      # optional: regenerate the sample voices (already in samples/)
python analyze_audio.py samples/voice_a_low.wav --compare samples/voice_b_high.wav --out results/   # Week 1

python app.py                            # demo studio at http://127.0.0.1:7860 (not real cloning)
pip install torch torchaudio && pip install -r requirements-tts.txt
python app.py --backend xtts --accept-cpml    # real cloning; --accept-cpml = you accept the non-commercial licence
pytest                                   # tests
```

## Project layout
```
analyze_audio.py        Week 1 CLI entry point
app.py                  Gradio web studio
src/vcstudio/
  config.py             all constants (FFT size, hop, mel bands, limits, languages)
  audio_io.py           load/save/normalise, reference-quality report, SNR estimate
  analyzer.py           STFT, Mel-dB, average spectrum, pYIN pitch, feature table
  visualize.py          waveform / spectrum / Mel / pitch panels, comparison figure
  denoise.py            high-pass, noise-profile learning, noisereduce, clean-skip rule
  watermark.py          chime, spread-spectrum watermark, metadata, provenance, verify
  consent.py            consent gate + hash-only consent log
  synth.py              source-filter voice synthesiser (samples, tests, mock)
  cloner.py             XTTSBackend + MockBackend + factory
  pipeline.py           orchestration: gate → clean → clone → mark → save → analyse
  ui_kit.py             theme, CSS and HTML snippets of the web UI
run.py  run_windows.bat  run.sh      one-command launchers
deploy/make_space.py    builds a Hugging Face Space folder
docs/HOSTING.md         hosting guide
tests/                  tests          notebooks/   Colab MVP
ETHICS.md  DEMO_SCRIPT.md  docs/images/
```

## How each feature works
**Analyzer (Week 1).** Audio is loaded as mono float32. The STFT cuts it into 2048-sample Hann windows (≈93 ms at 22.05 kHz), 512 samples apart, and applies the FFT to each. The Mel-spectrogram projects each frame onto 128 triangular filters spaced on the Mel scale (dense at low frequencies like human hearing) and converts to dB. pYIN tracks the fundamental frequency (f0). Features: median/min/max pitch, voiced ratio, spectral centroid ("brightness"), bandwidth, roll-off, zero-crossing rate. The CLI flags `--n-mels --n-fft --hop` change both the numbers and the plots (tested).

**Reference clean-up.** Reports duration, loudness, clipping and an SNR *estimate* (percentile proxy, capped at 60 dB). Then: 80 Hz high-pass → learn a noise profile from the quietest frames, accepted only if they are stationary and well below the speech → trim silence → cap at 30 s → `noisereduce`. Calibrated against ground truth on synthetic voices: gain is about +6 dB at ~17 dB SNR, +2 dB at ~22 dB, and negative on already-clean audio, so denoising is **skipped** when the clip is clean (profile SNR ≥ 25 dB, or proxy ≥ 45 dB). Without a trustworthy profile it uses adaptive gating capped at strength 0.6.

**Cloning.** XTTS-v2 encodes the reference into a speaker embedding, a GPT-style model predicts audio tokens for your text conditioned on it, and a neural vocoder produces 24 kHz audio. No per-speaker training (zero-shot). Generation is serialised with a lock and a one-at-a-time queue.

**Studio UI.** Record/upload, 17 languages, example texts, live reference-quality card, progress bar tied to real pipeline stages, original-vs-generated figure, numbers table, provenance JSON, downloads. Errors (no consent, too-short clip) show as toasts.

**Responsible AI.** Consent gate and hash-only log, audible chime, WAV metadata + provenance sidecar with audio hash, inaudible watermark, Verify tab. Limits are documented honestly in `ETHICS.md`.

## Troubleshooting
* **`AttributeError ... get_seq_length`** while generating: `transformers` is too new. Run `pip install "transformers>=4.57,<5"` and restart the runtime. Use `gradio>=5,<6` as well.
* **`BackendUnavailable`:** install PyTorch, then `requirements-tts.txt`.
* **No link in Colab:** run `!python -u app.py --backend xtts --accept-cpml --share 2>&1` from the project folder to see live output.
* **Model download looks stuck in Colab:** keep `USE_DRIVE = False`. Writing the model through Google Drive is very slow.
* **CPU-only XTTS is very slow:** use a GPU (Colab T4).
* **Windows "Application Control policy" errors** for `pip.exe` or DLLs: see section B above.
* **Beep at the start and end of the audio:** it is the audible AI-disclosure chime. Turn it off under *Fine-tune clean-up and watermark*.

## Licence
Code: MIT. **XTTS-v2 weights: Coqui Public Model License, non-commercial.**
