# Audio Enhancer: handoff from Windows to Linux (Ubuntu)

Written 2026-12-02 at the end of a Windows session. The project is moving permanently to Ubuntu on the same laptop (dual boot, NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM). Give this file to Claude at the start of the first Linux session.

Repository: https://github.com/beleonattila/audio-enhancer, base commit `39d20e3` ("Add a Strength setting to the RoFormer de-reverb step").

---

## 1. State of the code

The Windows checkout had three **uncommitted** changes. They are lost unless they were committed and pushed before leaving Windows. Check `git log` on Linux, and if they're missing, redo them from the description below.

1. **`scripts/separate.py`**: `soxr` was replaced by scipy's polyphase resampler. Windows Smart App Control blocked soxr's compiled module. On Linux soxr works, so this change is optional there, but it is harmless and keeps one dependency fewer.
   ```python
   # was: import numpy as np, soundfile as sf, soxr, torch
   import math
   import numpy as np, soundfile as sf, torch
   from scipy.signal import resample_poly
   ...
   # was: x = soxr.resample(x.mean(1), sr, SR, quality='VHQ').astype(np.float32)
   g = math.gcd(sr, SR)
   x = resample_poly(x.mean(1), SR // g, sr // g, window=('kaiser', 10.0)).astype(np.float32)
   ```
2. **`setup.sh`**: `envs/clearvoice` installs `scipy` instead of `soxr`. This goes with change 1.
3. **`README.md`**: a "Windows Smart App Control" paragraph in the Setup section. It is irrelevant on Linux and can be dropped.

---

## 2. Linux setup

Requirements: NVIDIA driver with CUDA 12.4 support, `uv`, `git`, bash.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: pipx install uv
git clone https://github.com/beleonattila/audio-enhancer.git
cd audio-enhancer
./setup.sh --all
```

- None of the Windows workarounds are needed. On Windows, Smart App Control blocked the Python build uv downloads and soxr's DLL, which forced a python.org Python 3.11 and `UV_PYTHON_PREFERENCE=only-system`. On Linux the plain `./setup.sh --all` should work as written.
- `setup.sh` already handles Linux paths (`bin/python` vs `Scripts/python.exe`, `envs/sep/bin/ffmpeg`).
- **Things that are Windows-specific in the repo and need a look on Linux:**
  - `panel.bat` and `.claude/launch.json` point at `.venv/Scripts/python.exe`. On Linux, start the panel with `.venv/bin/python panel/server.py` and change `runtimeExecutable` in `.claude/launch.json` to `.venv/bin/python`.
  - `panel/server.py` `open_folder()` uses `os.startfile`, which only exists on Windows. Use `xdg-open` on Linux.
  - `panel/server.py` `dialog()` opens tkinter file dialogs in a subprocess. Check that they open on Ubuntu; on Wayland, `-topmost` may not bring the dialog to the front. The `/api/load` route takes a path directly and avoids the dialog.
  - The resemble-enhance experiment stubs `deepspeed` and maps `PosixPath` to `WindowsPath`. Neither is needed on Linux.
- Verification used on Windows: in every env, `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` printed `2.5.1+cu124 True`.
- Model weights download into `models/` on first run (ClearerVoice SE took about 2 minutes including the download). VoiceFixer downloads to `~/.cache/voicefixer`.

---

## 3. What was tested on Windows

**Test clip:** synthetic, because there is no sample audio in the repo. Windows text-to-speech (English) produced a 16.7 s speech clip. The script below added room reverb (RT60 about 0.8 s), brown fan noise and 50/100 Hz hum at 10 dB SNR, written at 48 kHz / 24-bit. On Linux, use a **real Hungarian podcast excerpt** instead: it is the only test that matters (see section 5). To recreate a synthetic clip, take any clean speech WAV and run this with `.venv/bin/python degrade.py clean.wav raw/test_noisy_reverb.wav`:

```python
import sys, numpy as np, soundfile as sf
from scipy.signal import resample_poly, fftconvolve, lfilter
x, sr = sf.read(sys.argv[1]); x = x if x.ndim == 1 else x.mean(1)
x = resample_poly(x, 48000, sr); sr = 48000
rng = np.random.default_rng(0)
t = np.arange(int(0.9 * sr)) / sr
ir = rng.standard_normal(t.size) * np.exp(-6.9 * t / 0.8); ir[0] = 1.0; ir /= np.abs(ir).max()
wet = fftconvolve(x, ir)[:x.size]; wet /= np.abs(wet).max()
y = 0.55 * x / np.abs(x).max() + 0.45 * wet
n = lfilter([1], [1, -0.95], rng.standard_normal(y.size)); n /= n.std()
tt = np.arange(y.size) / sr; n += 0.6 * np.sin(2 * np.pi * 50 * tt) + 0.3 * np.sin(2 * np.pi * 100 * tt)
n *= np.sqrt(np.mean(y**2) / np.mean(n**2) / 10 ** (10.0 / 10))
z = y + n; z *= 0.7 / np.abs(z).max()
sf.write(sys.argv[2], z.astype(np.float32), sr, subtype='PCM_24')
```

**Driving the panel without the file dialog:** `POST /api/load` with `{"path": "<abs path>"}`, reload the page, press Run. Poll `GET /api/progress` until `running` is false. The output lands in `out/panel/<stem>/<timestamp>/final.wav` and `final.mp3`.

**Result of the full 10-step default pipeline** (169 s with step 1 cached). Levels are relative to the speech level; lower is better for noise.

| | Noise in pauses | Reverb tail | 50/100 Hz hum | SI-SDR vs clean |
|---|---|---|---|---|
| Input | -10.5 dB | -9.3 dB | -16.7 dB | -2.7 dB |
| After step 1 (ClearerVoice SE) | -32.7 dB | -31.6 dB | -23.3 dB | -2.0 dB |
| After step 2 (Separate + Sidon) | -14.9 dB | -14.9 dB | -22.6 dB | -23.7 dB |
| Final | -18.6 dB | -17.6 dB | -23.2 dB | -7.6 dB |

- Step 2 (MossFormer2 2-speaker separation, then Sidon on each voice) put tonal, striped noise back into the pauses and added clicks at word onsets. Dropout repair (step 4) had to patch 5.1 s of the 16.7 s.
- On this clip, step 1 alone beat the whole chain.
- **Caveat:** the voice was English TTS with a single speaker, which is not what Sidon or a 2-speaker separator expects. This doesn't prove the default pipeline is worse on real recordings. The README's comparison on real episodes found Sidon → DeepFilterNet3 best.
- `eval/score.py` was not run, because it fetches UTMOS model code from GitHub through `torch.hub` at run time. The comparison used `eval/floor.py`, `eval/stats.py`, `eval/spec.py` and SI-SDR.

---

## 4. Candidate tools researched (December 2026)

Constraints: free/open, fits a **6 GB** GPU, 48 kHz output, works on **Hungarian** speech. Licenses and VRAM figures come from model cards and papers. None of these is installed or tested yet.

| Priority | Tool | What it would do | Notes |
|---|---|---|---|
| 1 | **DialogueSidon2** (sarulab-speech) — https://huggingface.co/sarulab-speech/DialogueSidon2 | Replace the weak "Separate + Sidon" step. Separates and restores exactly 2 speakers in one model. | 0.6B parameters (about 2.4 GB FP32 weights). Outputs **24 kHz**, so it needs Sidon or FlashSR after it. License **CC BY-NC 4.0** (non-commercial). Inference lives in the `sarulab-speech/Sidon` repo: `python -m sidon.dialoguesidon2.infer --model <download> --output-dir out dialogue.wav`. The original DialogueSidon was trained only on English + Mandarin phone calls, so check Hungarian quality. Community speed-ups (FastDialogueSidon) target Linux. |
| 2 | **FlashSR** — https://huggingface.co/YatharthS/FlashSR | Bandwidth extension, 16/24 kHz → 48 kHz, in one step. | Small, about 22× faster than AudioSR at similar quality (paper's own figures). Language-independent. Pairs with DialogueSidon2. **Apollo** is an alternative trained specifically on low-bitrate MP3 damage, which matches the 68 kbps sources. |
| 3 | **Distill-MOS** (`pip install distillmos`, Microsoft) and **UTMOSv2** | Better quality scoring next to DNSMOS/UTMOS22 in `eval/`. | Distill-MOS is built on XLS-R (multilingual), so it should transfer to Hungarian. UTMOS/UTMOSv2 were trained mostly on English/Japanese, so treat their scores as rough guides. |
| 4 | **URGENT 2025 baseline** (TF-GridNet, ESPnet) — https://github.com/urgent-challenge | A cautious, non-generative pre-cleaner. | About 8.5M parameters, Linux-friendly. The 2025 challenge winner was also non-generative, and ClearerVoice SE (same kind) did best in the Windows test. |
| 5 | **SGMSE+ EARS-Reverb 48 kHz** — https://huggingface.co/sp-uhh/speech-enhancement-sgmse | Alternative de-reverb step at native 48 kHz. | Older diffusion model, slow. |
| watch | **Stream.FM** (sp-uhh) | Real-time flow-matching restoration (enhancement, de-reverb, codec cleanup, bandwidth extension). | Checkpoints were "coming soon" as of the last check. |

**Ruled out:**
- **AuK / AuK-Flash** (Tencent, MIT): strong at enhancement, but peaks at about 16.75 GiB even with CPU offload.
- **resemble-enhance**: needs more than 6 GB.
- **StuPASE** and **LLaSE-G1**: 16 kHz and English/Chinese-centric, so risky for Hungarian.
- **NVIDIA A2SB** and **NeMo dereverb**: non-commercial or research-only licenses.
- **Phonos**: unverified.

**What Linux adds on the same 6 GB card:** no Smart App Control, cleaner installs, and working Triton / `torch.compile` for speeding up the generative models (Sidon, DialogueSidon2, FlashSR). On Windows these were effectively unavailable with PyTorch 2.5.1. Linux gives **no extra VRAM**, so run one GPU model at a time (the README warns that contention made runs 10–50× slower).

---

## 5. Hungarian-specific notes

- **Sidon** has seen Hungarian: FLEURS-R (102 languages, about 10 hours each) is part of its training data. The README's model comparison was run on real episodes of this (Hungarian) podcast, so the core Sidon → DeepFilterNet3 chain is already validated on these speakers.
- **Listen for vowel and consonant length.** Length is phonemic in Hungarian (e.g. *kor*/*kór*, *hal*/*hall*). A generative model trained mostly on English may shorten or blur it. `eval/dropouts.py` catches lost syllables, but not shortened sounds.
- Language-independent (safe): DeepFilterNet3, ClearerVoice SE, MossFormer2, WPE, RoFormer/UVR, FlashSR/Apollo, TF-GridNet.
- Language-dependent (check by ear): Sidon (covered), DialogueSidon2 (trained on English + Mandarin only), StuPASE and LLaSE-G1 (avoid).

---

## 6. Suggested next steps on Linux

1. Clone, run `./setup.sh --all`, confirm torch + CUDA in every env, and fix the Windows-only bits in section 2 (launch.json, `os.startfile`, file dialogs).
2. Put 1–2 real Hungarian excerpts (60 s, two speakers, with some overlap) in `raw/`. Run the default pipeline and the `natural` preset, and score them with `eval/score.py`, `eval/floor.py` and `eval/dropouts.py`.
3. Add **Distill-MOS** to `eval/score.py`.
4. Write an experiment runner (`experiments/dialoguesidon2_run.py`, own env `envs/dsidon2`) for **DialogueSidon2 → FlashSR**. Compare it with the current "Separate + Sidon" step on the overlap-heavy excerpt: scores, plus listening for vowel and consonant length.
5. If it wins, add it as a panel step in `panel/engine.py` with help text in `panel/help.py`.
