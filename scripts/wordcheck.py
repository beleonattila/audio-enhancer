"""Word check: finds the places where an enhancer changed the words, so only those need listening to.

usage: python wordcheck.py original enhanced [--label NAME] [--start S --dur D] [--lang hu] [--out DIR]
env:   .venv (transformers, rapidfuzz: ./experiments/setup_candidates.sh eval). Whisper large-v3-turbo, ~2 GB VRAM.

1. Whisper transcribes both versions with word timings, in the same chunks (cut at pauses of the original, so the
   two transcripts line up).
2. The two word sequences are aligned. Every difference is a candidate.
3. Each candidate is scored by forcing Whisper to read the original's words against the enhanced audio and the
   enhanced words against the original audio. `score` = how much less likely (mean nats per token) each audio makes
   the other version's words. A real change scores high: the enhanced audio no longer supports what was said, or the
   original never contained what the enhanced version says. Whisper merely spelling the same sounds differently
   scores low, because each audio supports both readings.
The enhanced file must be time-aligned with the original (every pipeline step keeps the timing).

Output: <out>/check.json (default dataset/checks/<stem>__<label>/): the words of both transcripts with timings and
scores, and the flags sorted by score. Review them in the control panel (Word check), which saves verdicts to
dataset/verdicts.jsonl and turns 'revert' verdicts into fixes.json ranges.
"""
import argparse, json, os, re, subprocess, sys, time, unicodedata
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from enhance import FF  # noqa: E402

ASR = 'openai/whisper-large-v3-turbo'
SR = 16000


def load16(path, start=0.0, dur=None):
    cmd = [FF, '-v', 'error', '-ss', str(start)] + (['-t', str(dur)] if dur else []) + \
          ['-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def chunk_bounds(x, lo=20.0, hi=29.5):
    """Chunk edges in samples, each cut at the quietest 50 ms frame 20-29.5 s after the previous edge."""
    n = int(.05 * SR); k = len(x) // n
    db = 10 * np.log10((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12)
    edges = [0]
    while len(x) - edges[-1] > hi * SR:
        a, b = (edges[-1] + int(lo * SR)) // n, (edges[-1] + int(hi * SR)) // n
        edges.append((a + int(np.argmin(db[a:b]))) * n + n // 2)
    return edges + [len(x)]


def norm(w):
    return re.sub(r'[^\w]', '', unicodedata.normalize('NFC', w.lower()))


class Whisper:
    def __init__(self, lang, dev):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        self.proc = WhisperProcessor.from_pretrained(ASR)
        self.model = WhisperForConditionalGeneration.from_pretrained(ASR, torch_dtype=torch.float16).to(dev).eval()
        self.tok, self.lang, self.dev = self.proc.tokenizer, lang, dev
        self.special = set(self.tok.all_special_ids) | {i for t, i in self.tok.get_vocab().items() if t.startswith('<|')}

    @torch.no_grad()
    def encode(self, x):
        f = self.proc(x, sampling_rate=SR, return_tensors='pt').input_features.to(self.dev, torch.float16)
        return f, self.model.model.encoder(f).last_hidden_state

    @torch.no_grad()
    def transcribe(self, feat, dur):
        """-> prompt ids, words [{w, ids, t0, t1}] (times in s from the chunk start)."""
        g = self.model.generate(feat, language=self.lang, task='transcribe', num_beams=1, do_sample=False,
                                return_token_timestamps=True, return_dict_in_generate=True)
        seq = g['sequences'][0].tolist(); ts = g['token_timestamps'][0].float().cpu().numpy()   # token start times
        first = next((i for i, t in enumerate(seq) if t not in self.special), len(seq))
        prompt = seq[:first]
        words, cur = [], None
        for i in range(first, len(seq)):
            t = seq[i]
            if t in self.special: continue
            piece = self.tok.convert_ids_to_tokens(t)
            if cur is None or piece.startswith('Ġ'):
                cur = dict(ids=[], t0=float(ts[i])); words.append(cur)
            cur['ids'].append(t); cur['t1'] = float(ts[min(i + 1, len(ts) - 1)])
        for w in words:
            w['w'] = self.tok.decode(w['ids']).strip()
            w['t1'] = min(max(w['t1'], w['t0'] + 0.05), dur)
        return prompt, [w for w in words if norm(w['w'])]

    @torch.no_grad()
    def token_logprobs(self, enc, prompt, ids):
        """Log-probability of each token of `ids` given the audio (teacher forcing)."""
        if not ids: return np.zeros(0)
        x = torch.tensor([prompt + ids], device=self.dev)
        logits = self.model(encoder_outputs=(enc,), decoder_input_ids=x[:, :-1]).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        pos = torch.arange(len(prompt) - 1, x.shape[1] - 1, device=self.dev)
        return lp[pos, x[0, len(prompt):]].cpu().numpy()


def word_scores(W, words, enc_own, enc_other, prompt):
    """Per word: summed token log-probability under its own audio and under the other audio."""
    ids = [t for w in words for t in w['ids']]
    a, b = W.token_logprobs(enc_own, prompt, ids), W.token_logprobs(enc_other, prompt, ids)
    i = 0
    for w in words:
        n = len(w['ids']); w['lp'] = float(a[i:i + n].sum()); w['lp_x'] = float(b[i:i + n].sum()); i += n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('original'); ap.add_argument('enhanced')
    ap.add_argument('--label', default=None, help='name of the enhancement (default: the enhanced file name)')
    ap.add_argument('--start', type=float, default=0.0); ap.add_argument('--dur', type=float, default=None)
    ap.add_argument('--lang', default='hu'); ap.add_argument('--out', default=None)
    ap.add_argument('--pad', type=float, default=0.15, help='seconds added around each flagged span')
    a = ap.parse_args()
    label = a.label or os.path.splitext(os.path.basename(a.enhanced))[0]
    stem = os.path.splitext(os.path.basename(a.original))[0]
    out = a.out or os.path.join(ROOT, 'dataset', 'checks', re.sub(r'[^\w\-]+', '_', f"{stem}__{label}").strip('_'))
    os.makedirs(out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t_start = time.time()

    xo, xe = load16(a.original, a.start, a.dur), load16(a.enhanced, a.start, a.dur)
    if abs(len(xo) - len(xe)) > SR:
        sys.exit(f"the files differ in length by {abs(len(xo) - len(xe)) / SR:.1f} s: they must be time-aligned")
    n = min(len(xo), len(xe)); xo, xe = xo[:n], xe[:n]
    edges = chunk_bounds(xo)
    W = Whisper(a.lang, dev)
    from rapidfuzz.distance import Levenshtein

    chunks, flags = [], []
    for c, (s0, s1) in enumerate(zip(edges[:-1], edges[1:])):
        if s1 - s0 < SR // 2: continue
        t0, dur = s0 / SR, (s1 - s0) / SR
        fo, eo = W.encode(xo[s0:s1]); fe, ee = W.encode(xe[s0:s1])
        po, wo = W.transcribe(fo, dur); pe, we = W.transcribe(fe, dur)
        word_scores(W, wo, eo, ee, po); word_scores(W, we, ee, eo, po)
        for w in wo + we:
            w['t0'] = round(w['t0'] + t0, 2); w['t1'] = round(w['t1'] + t0, 2); w['lp'] = round(w['lp'], 3)
            w['lp_x'] = round(w['lp_x'], 3); w['n'] = len(w.pop('ids'))
        chunks.append(dict(t0=round(t0, 2), t1=round(s1 / SR, 2), orig=wo, enh=we))
        A, B = [norm(w['w']) for w in wo], [norm(w['w']) for w in we]
        groups = []   # adjacent differences (e.g. an insert next to a replace) form one span
        for op in Levenshtein.opcodes(A, B):
            if op.tag == 'equal': continue
            if groups and groups[-1][1] == op.src_start and groups[-1][3] == op.dest_start:
                groups[-1][1], groups[-1][3] = op.src_end, op.dest_end
            else:
                groups.append([op.src_start, op.src_end, op.dest_start, op.dest_end])
        for o0, o1, e0, e1 in groups:
            O, E = wo[o0:o1], we[e0:e1]
            # loss: how much less the other audio supports these words than their own audio (nats per token)
            loss = sum(w['lp'] - w['lp_x'] for w in O + E)
            ntok = sum(w['n'] for w in O + E)
            span = O or E
            fl = dict(chunk=len(chunks) - 1, kind='changed' if O and E else 'lost' if O else 'added',
                      t0=round(max(t0, min(w['t0'] for w in span) - a.pad), 2),
                      t1=round(min(s1 / SR, max(w['t1'] for w in span) + a.pad), 2),
                      orig=' '.join(w['w'] for w in O), enh=' '.join(w['w'] for w in E),
                      oi=[o0, o1], ei=[e0, e1],
                      score=round(loss / max(ntok, 1), 3),
                      orig_conf=round(float(np.mean([w['lp'] / w['n'] for w in O])), 3) if O else None)
            flags.append(fl)
        print(f"chunk {c + 1}/{len(edges) - 1}  {s1 / SR:.0f}/{n / SR:.0f}s elapsed  {len(flags)} differences", flush=True)

    flags.sort(key=lambda f: -f['score'])
    for i, f in enumerate(flags): f['id'] = i
    nwords = sum(len(c['orig']) for c in chunks)
    res = dict(version=1, original=os.path.abspath(a.original), enhanced=os.path.abspath(a.enhanced), label=label,
               start=a.start, duration=n / SR, lang=a.lang, asr=ASR, created=time.strftime('%Y-%m-%d %H:%M'),
               words=nwords, chunks=chunks, flags=flags)
    with open(os.path.join(out, 'check.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False)
    strong = sum(f['score'] >= 1.0 for f in flags)
    print(f"done wordcheck: {nwords} words, {len(flags)} differences, {strong} with score >= 1.0, "
          f"{time.time() - t_start:.0f}s -> {out}/check.json")
    for f in flags[:15]:
        print(f"  {int(f['t0'] // 60)}:{f['t0'] % 60:04.1f}  {f['score']:5.2f}  {f['kind']:7s} "
              f"{f['orig'] or '-'!r} -> {f['enh'] or '-'!r}")


if __name__ == '__main__':
    main()
