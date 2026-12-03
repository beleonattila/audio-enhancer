"""DialogueSidon2 (sarulab-speech): 2-speaker dialogue separation + restoration in one deterministic forward pass.
usage: python dialoguesidon2_run.py in.wav out.wav [--out-mode mix|stereo] [--speakers] [--start S --dur D] [--cpu]
env:   envs/dsidon2 (torch 2.8.0 exactly: the release is a torch.export program exported with 2.8.0)

out.wav is 48 kHz: 'mix' (default) = both restored speakers summed to mono, 'stereo' = speaker 1 left, speaker 2 right.
The model itself outputs 24 kHz, so out.wav has no content above 12 kHz: follow it with a bandwidth-extension step
(Sidon, LavaSR, ClearerVoice SR). --speakers also writes out_spk1.wav / out_spk2.wav at the native 24 kHz.

Long inputs are processed in the model's 30 s windows with 5 s overlap. The speaker order of each window is aligned
to the previous one by output correlation in the overlap (as in the release's ds2_infer.separate), but the result
is streamed to disk instead of being concatenated in memory, so hour-long files keep memory flat.
Weights (~1.4 GB, CC BY-NC 4.0) are downloaded from Hugging Face into models/dsidon2 on first run.
"""
import argparse, os, sys, time
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--out-mode', choices=['mix', 'stereo'], default='mix')
ap.add_argument('--speakers', action='store_true', help='also write <out>_spk1.wav and <out>_spk2.wav (24 kHz)')
ap.add_argument('--start', type=float, default=0); ap.add_argument('--dur', type=float, default=None)
ap.add_argument('--weights', default=os.path.join(ROOT, 'models', 'dsidon2'))
ap.add_argument('--cpu', action='store_true')
a = ap.parse_args()

FILES = ['separator.pt2', 'vae_decoder.pt2', 'metadata.json', 'ds2_infer.py']
if not all(os.path.exists(os.path.join(a.weights, f)) for f in FILES):
    from huggingface_hub import snapshot_download
    snapshot_download('sarulab-speech/DialogueSidon2', allow_patterns=FILES, local_dir=a.weights)
sys.path.insert(0, a.weights)
import ds2_infer as D  # noqa: E402

t0 = time.time()
device = 'cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
models = D.load(a.weights, device)
meta = models['meta']
print(f"loaded DialogueSidon2 on {device} in {time.time() - t0:.1f}s")

info = sf.info(a.inp)
s0 = int(a.start * info.samplerate)
n = info.frames - s0 if a.dur is None else min(int(a.dur * info.samplerate), info.frames - s0)
x, sr = sf.read(a.inp, start=s0, frames=n, dtype='float32', always_2d=True)
# Level handling as in ds2_infer.separate: the whole input is scaled to peak 0.9, then each window is separated at
# peak 0.9 and scaled back, so the windows keep their relative level.
wave = D.prepare(torch.from_numpy(x.T.copy()), sr)  # [1, N24]
del x
SR = D.SAMPLE_RATE
win, ov = int(meta['window_seconds'] * SR), int(meta['overlap_seconds'] * SR)
total = wave.size(-1)
starts = D.window_starts(total, win, ov)

base = os.path.splitext(a.out)[0]
out_ch = 1 if a.out_mode == 'mix' else 2
fo = sf.SoundFile(a.out, 'w', 48000, out_ch, 'PCM_24')
fs = [sf.SoundFile(f"{base}_spk{i + 1}.wav", 'w', SR, 1, 'PCM_24') for i in range(2)] if a.speakers else []


def emit(y):
    """Write finished 24 kHz speaker audio [2, L]."""
    y = y.numpy()
    for i, f in enumerate(fs):
        f.write(y[i])
    z = resample_poly(y.T, 2, 1, axis=0, window=('kaiser', 10.0)).astype(np.float32)  # 24 -> 48 kHz
    fo.write(z.sum(1, keepdims=True) if a.out_mode == 'mix' else z)


pending, end_before, swaps = None, 0, 0   # pending: output not yet written, ending at end_before
for k, st in enumerate(starts):
    chunk = wave[:, st:st + win]
    peak = float(chunk.abs().max())
    out = (torch.zeros(2, chunk.size(-1)) if peak <= 0 else
           D.separate_window(chunk / peak * 0.9, models).float().cpu() * (peak / 0.9))
    if pending is None:
        pending = out
    else:
        shared = end_before - st
        before, now = pending[:, -shared:], out[:, :shared]
        direct = D._similarity(before[0], now[0]) + D._similarity(before[1], now[1])
        swapped = D._similarity(before[0], now[1]) + D._similarity(before[1], now[0])
        if swapped > direct:
            out, swaps = out[[1, 0]], swaps + 1
        emit(pending[:, :-shared])
        fade = torch.linspace(0.0, 1.0, shared).unsqueeze(0)
        pending = torch.cat([pending[:, -shared:] * (1 - fade) + out[:, :shared] * fade, out[:, shared:]], -1)
    end_before = st + chunk.size(-1)
    print(f"window {k + 1}/{len(starts)}  {end_before / SR:.1f}/{total / SR:.1f}s elapsed {time.time() - t0:.0f}s", flush=True)
emit(pending)
fo.close()
for f in fs:
    f.close()
dt = time.time() - t0
print(f"done {total / SR:.1f}s audio in {dt:.1f}s -> {dt / (total / SR) * 60:.2f} compute-s/min, "
      f"{len(starts)} windows, {swaps} speaker-order swaps, peak VRAM "
      f"{torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else 0:.2f} GB")
