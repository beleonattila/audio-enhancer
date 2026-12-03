#!/bin/bash
# Runs the current tools and every candidate on each excerpt in work/candidates/input/*.wav (except full.wav), then
# scores them with eval/compare.py. Outputs: work/candidates/out/<excerpt>/<system>.wav, scores.md, transcripts/.
#   ./experiments/compare_candidates.sh [excerpt.wav ...]
# Needs ./setup.sh --all and ./experiments/setup_candidates.sh; systems whose env is missing are skipped (the rejected
# candidates are not installed by default). One GPU model at a time (6 GB card).
cd "$(dirname "$0")/.."
R=$PWD; FF=$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
INPUTS=("$@"); [ ${#INPUTS[@]} -eq 0 ] && INPUTS=($(ls work/candidates/input/*.wav | grep -v '/full'))

for IN in "${INPUTS[@]}"; do
  O=work/candidates/out/$(basename "$IN" .wav); mkdir -p "$O/logs"; T=$O/timings.txt; : > "$T"
  run() {  # run <system> <command...>: skip if done, log time + exit code
    local s=$1; shift
    [ -f "$O/$s.wav" ] && { echo "$s (cached)"; return; }
    [[ $1 == envs/* && ! -x $1 ]] && { echo "$s (skipped: ${1%/bin/python} not installed)"; return; }
    local t=$(date +%s.%N); "$@" > "$O/logs/$s.log" 2>&1; local rc=$?
    local dt=$(echo "$(date +%s.%N) - $t" | bc)
    printf '%-18s rc=%d %6.1fs\n' "$s" $rc "$dt" | tee -a "$T"
    [ $rc -ne 0 ] && { tail -3 "$O/logs/$s.log" | sed 's/^/    /'; rm -f "$O/$s.wav"; }
  }
  sum2() {  # sum2 <out> <a.wav> <b.wav> [ref_a ref_b]: add two voices, each scaled to its reference's RMS
    .venv/bin/python -I - "$@" <<'EOF'
import sys, numpy as np, soundfile as sf
from scipy.signal import resample_poly
def rd(p):
    x, sr = sf.read(p, dtype='float32', always_2d=True); x = x.mean(1)
    return resample_poly(x, 48000 // 1000, sr // 1000).astype(np.float32) if sr != 48000 else x
out, a, b = sys.argv[1:4]; ys = [rd(a), rd(b)]
if len(sys.argv) > 5:
    for i, ref in enumerate(sys.argv[4:6]):
        r = rd(ref); ys[i] *= np.sqrt(np.mean(r**2)) / max(np.sqrt(np.mean(ys[i]**2)), 1e-9)
n = min(map(len, ys)); sf.write(out, ys[0][:n] + ys[1][:n], 48000, subtype='FLOAT')
EOF
  }
  echo "=== $(basename "$IN")"
  [ -f "$O/original.wav" ] || "$FF" -hide_banner -loglevel error -y -i "$IN" -ac 1 -ar 48000 -c:a pcm_f32le "$O/original.wav"
  W=$O/work; mkdir -p "$W"

  # --- current tools
  run sidon       envs/sidon/bin/python scripts/sidon_enhance.py "$O/original.wav" "$O/sidon.wav" --seg 30
  run sidon_dfn   envs/dfn/bin/python scripts/dfn_enhance.py "$O/sidon.wav" "$O/sidon_dfn.wav" --atten 15
  run cvse        envs/clearvoice/bin/python experiments/clearvoice_run.py "$O/original.wav" "$O/cvse.wav" se48
  sep_sidon() {
    envs/clearvoice/bin/python scripts/separate.py "$O/original.wav" "$W/sep" &&
    envs/sidon/bin/python scripts/sidon_enhance.py "$W/sep_1.wav" "$W/sep_1s.wav" --seg 30 &&
    envs/sidon/bin/python scripts/sidon_enhance.py "$W/sep_2.wav" "$W/sep_2s.wav" --seg 30 &&
    sum2 "$O/sep_sidon.wav" "$W/sep_1s.wav" "$W/sep_2s.wav" "$W/sep_1.wav" "$W/sep_2.wav"
  }
  run sep_sidon sep_sidon

  # --- candidate 1: DialogueSidon2 (+ bandwidth extension)
  run ds2         envs/dsidon2/bin/python experiments/dialoguesidon2_run.py "$O/original.wav" "$O/ds2.wav" --speakers
  [ -f "$O/ds2_spk1.wav" ] && mv "$O"/ds2_spk[12].wav "$W/"
  ds2_sidon() {
    envs/sidon/bin/python scripts/sidon_enhance.py "$W/ds2_spk1.wav" "$W/ds2_1s.wav" --seg 30 &&
    envs/sidon/bin/python scripts/sidon_enhance.py "$W/ds2_spk2.wav" "$W/ds2_2s.wav" --seg 30 &&
    sum2 "$O/ds2_sidon.wav" "$W/ds2_1s.wav" "$W/ds2_2s.wav" "$W/ds2_spk1.wav" "$W/ds2_spk2.wav"
  }
  run ds2_sidon ds2_sidon
  run ds2_lavasr  envs/lavasr/bin/python experiments/candidate_run.py lavasr "$O/ds2.wav" "$O/ds2_lavasr.wav" --cutoff 6000

  # --- candidates 2-7
  run lavasr      envs/lavasr/bin/python experiments/candidate_run.py lavasr "$O/original.wav" "$O/lavasr.wav" --cutoff 4500
  run lavasr_dn   envs/lavasr/bin/python experiments/candidate_run.py lavasr "$O/original.wav" "$O/lavasr_dn.wav" --denoise --cutoff 4500
  run tfrestormer envs/tfrestormer/bin/python experiments/candidate_run.py tfrestormer "$O/original.wav" "$O/tfrestormer.wav"
  run apollo      envs/apollo/bin/python experiments/candidate_run.py apollo "$O/original.wav" "$O/apollo.wav"
  run streamfm_se envs/streamfm/bin/python experiments/candidate_run.py streamfm "$O/original.wav" "$O/streamfm_se.wav" --task se
  run streamfm_derev envs/streamfm/bin/python experiments/candidate_run.py streamfm "$O/original.wav" "$O/streamfm_derev.wav" --task derev
  run unipase     envs/unipase/bin/python experiments/candidate_run.py unipase "$O/original.wav" "$O/unipase.wav"

  echo "--- scoring"
  .venv/bin/python eval/compare.py "$O" > "$O/logs/compare.log" 2>&1 || tail -5 "$O/logs/compare.log"
done
