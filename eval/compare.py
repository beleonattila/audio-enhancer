"""Score every wav in a folder against the folder's original.wav, for comparing enhancement systems on one excerpt.
usage: compare.py <dir> [--lang hu] [--no-asr]          (run with the .venv python; needs ./experiments/setup_candidates.sh eval)
Writes <dir>/scores.csv, <dir>/scores.md and <dir>/transcripts/<system>.txt.

Columns:
  SIG BAK OVRL P808  DNSMOS P.835 / P.808 (Microsoft; trained on English-heavy data, but signal-level)
  UTMOS              UTMOS22 strong (naturalness; trained on English/Japanese TTS ratings: a rough guide for Hungarian)
  DMOS               Distill-MOS (Microsoft, XLS-R based: multilingual)
  bw                 effective bandwidth in Hz (99.5% of the energy above 1 kHz lies below it)
  floor              pause noise floor: 3rd-percentile 50 ms frame level relative to the 95th (speech) percentile, dB
  conf               Whisper mean token log-probability on the transcript (higher = the ASR is surer what was said)
  drift              character error rate of the system's transcript against the original's transcript, %. Not an
                     accuracy score (the original's transcript has errors too): high values mean the words changed,
                     e.g. a generative model inventing or dropping syllables. Read the transcripts to judge.
"""
import argparse, csv, glob, os, re, sys, unicodedata, warnings
import numpy as np, soundfile as sf, torch, librosa
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('--lang', default='hu'); ap.add_argument('--no-asr', action='store_true')
a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
files = sorted(glob.glob(os.path.join(a.dir, '*.wav')), key=lambda f: (os.path.basename(f) != 'original.wav', f))
assert files and os.path.basename(files[0]) == 'original.wav', 'the folder needs an original.wav'

from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos
utm = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
import distillmos
dmos = distillmos.ConvTransformerSQAModel().eval()

if not a.no_asr:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from rapidfuzz.distance import Levenshtein
    ASR = 'openai/whisper-large-v3-turbo'
    proc = WhisperProcessor.from_pretrained(ASR)
    asr = WhisperForConditionalGeneration.from_pretrained(ASR, torch_dtype=torch.float16).to(dev).eval()


def transcribe(x16):
    """30 s chunks (the same boundaries for every system) -> text, mean token log-probability."""
    texts, lps = [], []
    for i in range(0, len(x16), 30 * 16000):
        c = x16[i:i + 30 * 16000]
        if len(c) < 16000: break
        feat = proc(c, sampling_rate=16000, return_tensors='pt').input_features.to(dev, torch.float16)
        with torch.no_grad():
            g = asr.generate(feat, language=a.lang, task='transcribe', num_beams=1, do_sample=False,
                             return_dict_in_generate=True, output_scores=True)
        lp = asr.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)[0].float().cpu().numpy()
        lps.extend(lp[np.isfinite(lp)].tolist())
        texts.append(proc.batch_decode(g.sequences, skip_special_tokens=True)[0].strip())
    return ' '.join(texts), float(np.mean(lps)) if lps else float('nan')


def norm(t):
    t = unicodedata.normalize('NFC', t.lower())
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', t)).strip()


rows, ref_text = [], None
os.makedirs(os.path.join(a.dir, 'transcripts'), exist_ok=True)
for f in files:
    name = os.path.splitext(os.path.basename(f))[0]
    x, sr = sf.read(f, dtype='float32'); x = x.mean(1) if x.ndim > 1 else x
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000)
    d = dnsmos(torch.from_numpy(x16), 16000, personalized=False).numpy()  # [p808, sig, bak, ovrl]
    seg = 160000
    with torch.no_grad():
        us = [utm(torch.from_numpy(x16[i:i + seg])[None], 16000).item() for i in range(0, len(x16) - seg + 1, seg)]
        ds = [dmos(torch.from_numpy(x16[i:i + seg])[None]).item() for i in range(0, len(x16) - seg + 1, seg)]
    S = np.abs(librosa.stft(x, n_fft=4096)) ** 2; p = S.mean(1); fr = librosa.fft_frequencies(sr=sr, n_fft=4096)
    m = fr > 1000; c = np.cumsum(p[m]) / p[m].sum(); bw = fr[m][np.searchsorted(c, 0.995)]
    n = int(.05 * sr); k = len(x) // n; db = 10 * np.log10((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-14)
    pc = np.percentile(db, [3, 95])
    r = dict(system=name, SIG=d[1], BAK=d[2], OVRL=d[3], P808=d[0], UTMOS=np.mean(us), DMOS=np.mean(ds), bw=bw,
             floor=pc[0] - pc[1])
    if not a.no_asr:
        text, conf = transcribe(x16)
        open(os.path.join(a.dir, 'transcripts', name + '.txt'), 'w').write(text + '\n')
        if ref_text is None: ref_text = norm(text)
        r.update(conf=conf, drift=100 * Levenshtein.distance(norm(text), ref_text) / max(len(ref_text), 1))
    rows.append(r)
    print(' '.join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)

cols = list(rows[0])
with open(os.path.join(a.dir, 'scores.csv'), 'w', newline='') as fo:
    w = csv.DictWriter(fo, cols); w.writeheader(); w.writerows(rows)
fmt = dict(bw='{:.0f}', floor='{:.1f}', drift='{:.1f}')
with open(os.path.join(a.dir, 'scores.md'), 'w') as fo:
    fo.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for r in rows:
        fo.write('| ' + ' | '.join(r[c] if c == 'system' else fmt.get(c, '{:.2f}').format(r[c]) for c in cols) + ' |\n')
print(open(os.path.join(a.dir, 'scores.md')).read())
