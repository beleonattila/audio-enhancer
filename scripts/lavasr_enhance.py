"""LavaSR v2 bandwidth extension (YatharthS/LavaSR, Apache-2.0), segmented. Output: 48 kHz mono.

usage: python lavasr_enhance.py in.wav out.wav [--cutoff HZ|auto] [--denoise] [--seg 30] [--start S --dur D]
env:   envs/lavasr (torch 2.15+cu132). Weights download from Hugging Face on first run. About 0.4 s of compute per
       minute of audio and 0.2 GB of VRAM; runs on the CPU too.

LavaSR works on a 16 kHz copy of the input: everything below --cutoff comes from the input, everything above it is
generated (up to 24 kHz). So the input's own content above the cutoff, and anything above 8 kHz, is replaced.
The cutoff must sit where the real content ends: set it higher and the band between the content's end and the cutoff
stays empty. 'auto' (the default) looks for the sharp drop a codec low-pass or a phone line leaves in the long-term
spectrum and puts the cutoff just below it; with no sharp drop it uses 6 kHz. 6 kHz scored best after
DialogueSidon2 on the Hungarian test excerpts (Distill-MOS 4.46 vs 4.35 at 7 kHz and 4.34 at 8 kHz; docs/candidates.md).
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, soundfile as sf
from math import gcd
from scipy.signal import resample_poly, welch
from segproc import run_segmented

OUT_SR = 48000


def find_cutoff(path, start=0.0, dur=None, max_blocks=20):
    """Cutoff in Hz just below the sharpest high-frequency drop of the long-term spectrum, or None if there is none.
    Returns (cutoff, drop_db, nyquist)."""
    info = sf.info(path); sr = info.samplerate
    s0 = int(start * sr); s1 = info.frames if dur is None else min(info.frames, s0 + int(dur * sr))
    blk = 30 * sr; starts = list(range(s0, max(s0 + 1, s1 - sr), blk))
    starts = starts[::max(1, len(starts) // max_blocks)][:max_blocks]   # spread over long files
    acc = None
    for b in starts:
        x, _ = sf.read(path, start=b, stop=min(s1, b + blk), dtype='float32', always_2d=True)
        if len(x) < 4096: continue
        fr, p = welch(x.mean(1), sr, nperseg=4096)
        acc = p if acc is None else acc + p
    if acc is None: return None, 0.0, sr / 2
    S = 10 * np.log10(acc + 1e-20)
    band = lambda lo, hi: S[(fr >= lo) & (fr < hi)].mean()
    best, best_f = 0.0, None
    for f in np.arange(1500, min(8000, sr / 2 - 400) + 1, 50):
        d = band(f - 250, f) - band(f + 150, f + 400)          # level just below f minus level just above it
        if d > best: best, best_f = d, f
    if best >= 12:                                          # natural speech roll-off stays under ~9 dB here
        return int((best_f - 150) // 50 * 50), best, sr / 2
    return None, best, sr / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--cutoff', default='auto', help="Hz above which audio is generated, or 'auto' (default)")
    ap.add_argument('--denoise', action='store_true', help="run LavaSR's UL-UNAS denoiser first (light)")
    ap.add_argument('--seg', type=float, default=30); ap.add_argument('--ov', type=float, default=1.0)
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--dur', type=float, default=None)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()

    if a.cutoff in ('auto', '0'):
        cut, drop, nyq = find_cutoff(a.inp, a.start, a.dur)
        how = f"auto: {drop:.0f} dB drop" if cut else "auto: no sharp drop found"
        cut = cut or 6000
    else:
        cut, how, nyq = int(float(a.cutoff)), 'manual', sf.info(a.inp).samplerate / 2
    cut = int(min(cut, 8000, 0.95 * nyq))      # LavaSR sees 0-8 kHz; never ask for content the input cannot hold
    print(f"cutoff {cut} Hz ({how})", flush=True)

    import torch
    from LavaSR.model import LavaEnhance2
    from LavaSR.enhancer.linkwitz_merge import FastLRMerge
    dev = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    lava = LavaEnhance2("YatharthS/LavaSR", dev)
    lava.bwe_model.lr_refiner = FastLRMerge(device=dev, cutoff=cut, transition_bins=1024)

    def proc(x, sr):
        g = gcd(sr, 16000)
        w = resample_poly(x, 16000 // g, sr // g, window=('kaiser', 10.0)).astype(np.float32)
        with torch.inference_mode():
            y = lava.enhance(torch.from_numpy(w)[None].to(dev), denoise=a.denoise).float().cpu().numpy().reshape(-1)
        n = int(round(len(x) * OUT_SR / sr))
        return np.pad(y, (0, max(0, n - len(y))))[:n]

    t0 = time.time()
    run_segmented(a.inp, a.out, proc, OUT_SR, a.seg, a.ov, start=a.start, dur=a.dur)
    print(f"done lavasr: cutoff {cut} Hz ({how}), {sf.info(a.out).duration:.1f}s audio in {time.time() - t0:.1f}s",
          flush=True)


if __name__ == '__main__':
    main()
