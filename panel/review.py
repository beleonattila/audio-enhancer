"""Word check review: lists the flags of scripts/wordcheck.py, plays both versions of each flagged span and stores the
verdicts. Registered on the control panel server; the page is /review.

dataset/
  checks/<check>/check.json      written by scripts/wordcheck.py
  checks/<check>/fixes.json      the ranges this check has put into the repo's fixes.json (to update them later)
  verdicts.jsonl                 one line per verdict given, append-only; the last line per (check, flag) counts
  clips/<check>/<flag>_orig.flac, _enh.flac   the flagged span with 1.5 s of context, both versions, 48 kHz
'revert' verdicts become fixes.json ranges of the source file, which the Dropout repair step (panel) and enhance.py
apply: there the enhanced audio crossfades to the lightly denoised original.
"""
import io, json, os, subprocess, threading, time
import numpy as np, soundfile as sf
from flask import Blueprint, abort, jsonify, request, send_file

import engine

ROOT = engine.ROOT
DATA = os.path.join(ROOT, 'dataset')
CHECKS = os.path.join(DATA, 'checks')
VERDICTS = os.path.join(DATA, 'verdicts.jsonl')
CLIPS = os.path.join(DATA, 'clips')
FIXES = os.path.join(ROOT, 'fixes.json')
CTX = 1.5          # seconds of context around a flagged span in the clips
VALID = ('ok', 'revert', 'unsure')
bp = Blueprint('review', __name__)
LOCK = threading.Lock()
_checks = {}       # check id -> (mtime, data)


def load_check(cid):
    p = os.path.join(CHECKS, os.path.basename(cid), 'check.json')
    if not os.path.isfile(p): abort(404)
    m = os.path.getmtime(p)
    if cid not in _checks or _checks[cid][0] != m:
        with open(p, encoding='utf-8') as f: _checks[cid] = (m, json.load(f))
    return _checks[cid][1]


def verdicts(cid=None):
    """Current verdict per (check, flag id): the last line written for it."""
    cur = {}
    if os.path.exists(VERDICTS):
        with open(VERDICTS, encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                v = json.loads(line)
                if cid is None or v['check'] == cid: cur[(v['check'], v['flag']['id'])] = v
    return cur


def context(c, f, n=7):
    ch = c['chunks'][f['chunk']]
    o, e = ch['orig'], ch['enh']; (o0, o1), (e0, e1) = f['oi'], f['ei']
    j = lambda ws: ' '.join(w['w'] for w in ws)
    return dict(orig_before=j(o[max(0, o0 - n):o0]), orig_after=j(o[o1:o1 + n]),
                enh_before=j(e[max(0, e0 - n):e0]), enh_after=j(e[e1:e1 + n]))


def clip_path(cid, fid, which):
    return os.path.join(CLIPS, cid, f"{fid}_{which}.flac")


def make_clip(c, cid, f, which):
    """Cut the flagged span with context from the original or the enhanced file (48 kHz mono FLAC)."""
    p = clip_path(cid, f['id'], which)
    if os.path.exists(p): return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    src = c['original'] if which == 'orig' else c['enhanced']
    if not os.path.exists(src): abort(410, f"{src} no longer exists")
    t0 = max(0.0, c['start'] + f['t0'] - CTX); dur = f['t1'] - f['t0'] + 2 * CTX
    r = subprocess.run([engine.FF, '-v', 'error', '-ss', f"{t0:.3f}", '-t', f"{dur:.3f}", '-i', src, '-ac', '1',
                        '-ar', '48000', '-f', 'f32le', '-'], capture_output=True, check=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    tmp = p + '.tmp.flac'; sf.write(tmp, x, 48000, subtype='PCM_24'); os.replace(tmp, p)
    return p


def sync_fixes(cid, c):
    """Make fixes.json hold exactly this check's current 'revert' ranges (manual ranges are left alone)."""
    key = os.path.basename(c['original'])
    mine_p = os.path.join(CHECKS, cid, 'fixes.json')
    old = json.load(open(mine_p)) if os.path.exists(mine_p) else []
    new = sorted([round(c['start'] + v['flag']['t0'], 2), round(c['start'] + v['flag']['t1'], 2), 1.0]
                 for v in verdicts(cid).values() if v['verdict'] == 'revert')
    fx = json.load(open(FIXES, encoding='utf-8')) if os.path.exists(FIXES) else {}
    rest = [r for r in fx.get(key, []) if r not in old]
    fx[key] = rest + new
    if not fx[key]: fx.pop(key)
    with open(FIXES, 'w', encoding='utf-8') as f: json.dump(fx, f, indent=1, ensure_ascii=False)
    with open(mine_p, 'w') as f: json.dump(new, f)
    return len(new)


@bp.get('/review')
def page():
    return send_file(os.path.join(os.path.dirname(__file__), 'static', 'review.html'))


@bp.get('/api/review/checks')
def checks():
    out = []
    if os.path.isdir(CHECKS):
        allv = verdicts()
        for cid in sorted(os.listdir(CHECKS)):
            if not os.path.isfile(os.path.join(CHECKS, cid, 'check.json')): continue
            c = load_check(cid)
            n = sum(1 for (k, _), v in allv.items() if k == cid and v['verdict'])
            out.append(dict(id=cid, label=c['label'], source=os.path.basename(c['original']), created=c['created'],
                            flags=len(c['flags']), reviewed=n, duration=c['duration']))
    return jsonify(checks=out)


@bp.get('/api/review/<cid>')
def check(cid):
    c = load_check(cid)
    cur = verdicts(cid)
    flags = []
    for f in c['flags']:
        v = cur.get((cid, f['id']))
        flags.append(dict({k: f[k] for k in ('id', 't0', 't1', 'kind', 'orig', 'enh', 'score', 'orig_conf')},
                          **context(c, f), clip_off=round(min(CTX, c['start'] + f['t0']), 3),
                          verdict=v['verdict'] if v else None, note=v.get('note', '') if v else ''))
    return jsonify(id=cid, label=c['label'], source=os.path.basename(c['original']), enhanced=c['enhanced'],
                   start=c['start'], duration=c['duration'], words=c['words'], created=c['created'], ctx=CTX, flags=flags)


@bp.get('/api/review/<cid>/clip/<int:fid>/<which>')
def clip(cid, fid, which):
    if which not in ('orig', 'enh'): abort(404)
    c = load_check(cid)
    f = next((f for f in c['flags'] if f['id'] == fid), None)
    if f is None: abort(404)
    with LOCK: p = make_clip(c, cid, f, which)
    x, sr = sf.read(p, dtype='float32')
    # playback copy: both versions at the same level (loud frames at -18 dBFS), so the louder one doesn't sound better
    k = int(.02 * sr); fr = np.sqrt((x[:len(x) // k * k].reshape(-1, k) ** 2).mean(1)) if len(x) >= k else np.array([0.0])
    ref = np.percentile(fr, 90) if fr.size else 0
    if ref > 1e-5: x = x * (10 ** (-18 / 20) / ref)
    x = x / max(1.0, float(np.abs(x).max()) / 0.99)
    b = io.BytesIO(); sf.write(b, x, sr, format='FLAC', subtype='PCM_16'); b.seek(0)
    return send_file(b, mimetype='audio/flac', max_age=0)


@bp.post('/api/review/<cid>/verdict')
def verdict(cid):
    c = load_check(cid)
    j = request.json
    f = next((f for f in c['flags'] if f['id'] == j.get('id')), None)
    if f is None: abort(404)
    v = j.get('verdict')
    if v not in VALID + (None,): abort(400)
    with LOCK:
        clips = {w: os.path.relpath(make_clip(c, cid, f, w), DATA) for w in ('orig', 'enh')}
        row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), check=cid, label=c['label'],
                   source=os.path.basename(c['original']), original=c['original'], enhanced=c['enhanced'],
                   start=c['start'], lang=c['lang'], asr=c['asr'], flag=f, context=context(c, f), ctx_s=CTX,
                   clips=clips, verdict=v, note=(j.get('note') or '').strip())
        os.makedirs(DATA, exist_ok=True)
        with open(VERDICTS, 'a', encoding='utf-8') as fo: fo.write(json.dumps(row, ensure_ascii=False) + '\n')
        n = sync_fixes(cid, c)
    return jsonify(ok=True, reverts=n)
