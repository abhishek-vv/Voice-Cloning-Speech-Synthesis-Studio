# 2-minute demo video script

Record the screen with OBS or Loom (1080p). Use **your own voice** and, ideally, run on Colab/GPU so the clone is real. Total target: 2:00.

| Time | Screen | Say |
|---|---|---|
| 0:00-0:15 | Title / README top | "This is my Voice Cloning & Speech Synthesis Studio: five seconds of my voice, any text, and I can see exactly what the AI changed." |
| 0:15-0:40 | Terminal: `python analyze_audio.py me.wav --compare friend.wav` then open the comparison PNG | "Week 1: sound is just numbers. The FFT turns a waveform into frequencies; the Mel-spectrogram is how models see voice. My pitch is about X Hz, my friend's Y Hz, and you can see it in the stripes." |
| 0:40-1:10 | Web app, Studio tab: record 5-10 s, tick consent, type text, Generate | "I record a sample. Background noise is cleaned with noisereduce, then XTTS-v2 builds a speaker embedding and speaks my new sentence." Play the result. |
| 1:10-1:35 | Result tabs: Original vs generated plots, Numbers | "Side by side: same pitch range, similar timbre. Here are the differences." (point at one real difference) |
| 1:35-1:55 | Verify tab with the generated file; then a clean file | "Every output has a chime, metadata and an inaudible watermark. Verify detects it. This is not tamper-proof, and the README says so." |
| 1:55-2:00 | GitHub repo | "Code, tests and notebook are on GitHub. Thanks!" |

Tips: pre-load the model before recording (first run downloads ~2 GB); keep one retake of the generation; mention the non-commercial licence in the description.
