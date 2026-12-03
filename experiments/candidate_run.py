"""Runners for the candidate tools compared in experiments/compare_candidates.sh. One file, one tool per call; each
tool's imports are loaded only for that tool, so the same script runs in every candidate env.

usage: python candidate_run.py <tool> in.wav out.wav [--start S --dur D] [tool options]
  lavasr       envs/lavasr       LavaSR v2: bandwidth extension to 48 kHz (+ --denoise: its UL-UNAS denoiser first).
                                 Works on a 16 kHz copy of the input: everything below --cutoff (default 8 kHz) comes
                                 from the input, everything above is generated.
  tfrestormer  envs/tfrestormer  TF-Restormer offline (16 kHz in -> 48 kHz out), restoration + bandwidth extension.
  unipase      envs/unipase      UniPASE (WavLM-based universal enhancement), 48 kHz out via its PostNet.
  apollo       envs/apollo       Apollo codec restoration (44.1 kHz, trained on music), output resampled to 48 kHz.
  streamfm     envs/streamfm     Stream.FM flow matching, 16 kHz: --task se (denoise) | derev; output resampled to 48 kHz.
Repos are expected in work/candidates/repos (experiments/setup_candidates.sh), weights download on first use.
Output: 48 kHz mono float WAV covering the same span as the input.
"""
import argparse, os, subprocess, sys, tempfile, time, types
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from math import gcd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPOS = os.path.join(ROOT, 'work', 'candidates', 'repos')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from segproc import run_segmented  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('tool', choices=['lavasr', 'tfrestormer', 'unipase', 'apollo', 'streamfm'])
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--start', type=float, default=0); ap.add_argument('--dur', type=float, default=None)
ap.add_argument('--denoise', action='store_true', help='lavasr: run its denoiser before the bandwidth extension')
ap.add_argument('--cutoff', type=int, default=None, help='lavasr: Hz above which audio is generated (default 8000)')
ap.add_argument('--task', default='se', choices=['se', 'derev'], help='streamfm task')
ap.add_argument('--solver', default='5xeuler', help='streamfm ODE solver')
a = ap.parse_args()
OUT_SR = 48000


def rs(x, a_, b_):
    if a_ == b_: return x
    g = gcd(a_, b_)
    return resample_poly(x, b_ // g, a_ // g, window=('kaiser', 10.0)).astype(np.float32)


def fit(y, n):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


import torch  # noqa: E402
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
t0 = time.time()
seg, ov = 30.0, 1.0

if a.tool == 'lavasr':
    sys.path.insert(0, os.path.join(REPOS, 'LavaSR'))
    from LavaSR.model import LavaEnhance2
    from LavaSR.enhancer.linkwitz_merge import FastLRMerge
    lava = LavaEnhance2("YatharthS/LavaSR", dev)
    lava.bwe_model.lr_refiner = FastLRMerge(device=dev, cutoff=a.cutoff or 8000, transition_bins=1024)

    def proc(x, sr):
        w = torch.from_numpy(rs(x, sr, 16000))[None].to(dev)
        y = lava.enhance(w, denoise=a.denoise).float().cpu().numpy()
        return fit(y, int(round(len(x) * OUT_SR / sr)))

elif a.tool == 'tfrestormer':
    from tf_restormer import SEInference
    model = SEInference.from_pretrained(checkpoint_path="shinuh/tf-restormer-baseline", device=dev)

    def proc(x, sr):
        w = torch.from_numpy(rs(x, sr, 16000))
        with torch.inference_mode():
            y = model.process_waveform(w, fs_in=16000, fs_out=OUT_SR)['waveform'].float().cpu().numpy()
        return fit(y, int(round(len(x) * OUT_SR / sr)))

elif a.tool == 'unipase':
    # espnet is imported only for two small names in the PostNet: stand in for them instead of installing espnet
    abs_sep = types.ModuleType('espnet2.enh.separator.abs_separator')
    abs_sep.AbsSeparator = torch.nn.Module
    get_layer_mod = types.ModuleType('espnet2.torch_utils.get_layer_from_string')
    get_layer_mod.get_layer = lambda name: {'prelu': torch.nn.PReLU, 'relu': torch.nn.ReLU, 'gelu': torch.nn.GELU,
                                            'silu': torch.nn.SiLU, 'elu': torch.nn.ELU, 'tanh': torch.nn.Tanh}[name.lower()]
    for n in ('espnet2', 'espnet2.enh', 'espnet2.enh.separator', 'espnet2.torch_utils'):
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules['espnet2.enh.separator.abs_separator'] = abs_sep
    sys.modules['espnet2.torch_utils.get_layer_from_string'] = get_layer_mod
    sys.path.insert(0, os.path.join(REPOS, 'unipase'))
    from huggingface_hub import snapshot_download
    from models.unipase import UniPASE
    d = snapshot_download('Xiaobin-Rong/unipase', local_dir=os.path.join(ROOT, 'models', 'unipase'))
    model = UniPASE(dewavlm_ckpt_path=f'{d}/DeWavLM-Omni.pt', adapter_ckpt_path=f'{d}/Adapter.pt',
                    vocoder_ckpt_path=f'{d}/Vocoder_DWO-L1.pt', postnet_ckpt_path=f'{d}/PostNet.pt').to(dev).eval()
    seg, ov = 8.0, 1.0   # the model's own long-form script uses 8 s segments

    def proc(x, sr):
        w = torch.from_numpy(rs(x, sr, 16000))[None].to(dev)
        with torch.inference_mode():
            y = model(w, sr_in=16000, sr_out=OUT_SR, enable_plc=True).float().cpu().numpy()
        return fit(y, int(round(len(x) * OUT_SR / sr)))

elif a.tool == 'streamfm':
    repo = os.path.join(REPOS, 'streamfm')
    sys.path.insert(0, repo)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    name = {'se': 'streamfm_se_predgen', 'derev': 'streamfm_derev'}[a.task]
    ckpt = os.path.join(ROOT, 'models', 'streamfm', name + '.ckpt')
    with initialize_config_dir(config_dir=os.path.join(repo, 'config'), version_base='1.3'):
        cfg = compose(config_name=name)
    if 'initial_predictor_config_path' in cfg.model:   # the SE model loads a predictor model by repo-relative paths
        cfg.model.initial_predictor_config_path = os.path.join(repo, 'config', 'streamfm_se_predictor.yaml')
        cfg.model.initial_predictor_ckpt_path = os.path.join(ROOT, 'models', 'streamfm', 'streamfm_se_predictor.ckpt')
    model = instantiate(cfg.model)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict'])
    model = model.eval().to(dev)
    torch.manual_seed(0)
    seg, ov = 20.0, 1.0

    def proc(x, sr):
        y = torch.from_numpy(rs(x, sr, 16000))[None]
        with torch.inference_mode():
            xh = model.enhance(y, 16000, solver=a.solver, N=1, solver_args={}, return_all=False)
        return rs(fit(xh.float().cpu().numpy(), len(y[0])), 16000, OUT_SR)[:int(round(len(x) * OUT_SR / sr))]

elif a.tool == 'apollo':
    repo = os.path.join(REPOS, 'Apollo')
    seg, ov = 600.0, 1.0   # Apollo chunks internally (below); segproc only bounds memory per 10 min

    def proc(x, sr):
        with tempfile.TemporaryDirectory() as td:
            sf.write(f'{td}/in.wav', rs(x, sr, 44100), 44100, subtype='FLOAT')
            subprocess.run([sys.executable, 'inference.py', f'--in_wav={td}/in.wav', f'--out_wav={td}/out.wav',
                            '--device=auto', '--chunk-seconds=6', '--overlap-seconds=1', '--chunk-pad-seconds=1'],
                           cwd=repo, check=True)
            y, _ = sf.read(f'{td}/out.wav', dtype='float32', always_2d=True)
        return fit(rs(y.mean(1), 44100, OUT_SR), int(round(len(x) * OUT_SR / sr)))

run_segmented(a.inp, a.out, proc, OUT_SR, seg, ov, start=a.start, dur=a.dur)
n = sf.info(a.out).duration
vram = torch.cuda.max_memory_allocated() / 2**30 if dev == 'cuda' else 0
print(f"done {a.tool}: {n:.1f}s audio in {time.time() - t0:.1f}s -> {(time.time() - t0) / n * 60:.2f} compute-s/min; "
      f"peak VRAM {vram:.2f} GB (in-process)")
