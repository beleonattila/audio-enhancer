#!/bin/bash
# Environments for the candidate tools compared in experiments/compare_candidates.sh (see docs/candidates.md).
# Repos are cloned into work/candidates/repos at the commits tested, each tool gets its own venv in envs/.
#   ./experiments/setup_candidates.sh            the candidates still in use: lavasr apollo eval
#   ./experiments/setup_candidates.sh unipase    only the named ones (lavasr tfrestormer apollo streamfm unipase eval)
# TF-Restormer, Stream.FM and UniPASE were rejected (docs/candidates.md) and are built only when named, to reproduce
# the comparison. DialogueSidon2 (envs/dsidon2) and LavaSR (envs/lavasr) are also part of ./setup.sh --all.
set -e
cd "$(dirname "$0")/.."
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.uvpython}"
R=work/candidates/repos; mkdir -p "$R"
py() { echo "$1/bin/python"; }
clone() {  # clone <github repo> <dir> <commit>
  [ -d "$R/$2" ] || git clone -q https://github.com/$1.git "$R/$2"
  git -C "$R/$2" fetch -q --depth 50 origin 2>/dev/null || true
  git -C "$R/$2" checkout -q "$3"
}
venv() { [ -d "$1" ] || uv venv -q --python 3.11 "$1"; }
torch_new() {  # PyTorch 2.15 + CUDA 13.2, torchaudio 2.11.1 (its last release) from PyPI
  uv pip install -q --python "$(py "$1")" torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
  uv pip install -q --python "$(py "$1")" --no-deps torchaudio==2.11.1
}
torch_cu128() {  # torch_cu128 <env> <version>
  uv pip install -q --python "$(py "$1")" "torch==$2" "torchaudio==$2" --index-url https://download.pytorch.org/whl/cu128
}
SEL="${*:-lavasr apollo eval}"
want() { [[ " $SEL " == *" $1 "* ]]; }

if want lavasr; then   # LavaSR v2: bandwidth extension + UL-UNAS denoiser (Apache-2.0)
  clone ysharma3501/LavaSR LavaSR 33ac040
  venv envs/lavasr; torch_new envs/lavasr
  uv pip install -q --python "$(py envs/lavasr)" "./$R/LavaSR" huggingface_hub torch==2.15.0
  echo "lavasr ok"
fi
if want tfrestormer; then   # TF-Restormer (ICML 2026, MIT): needs torch < 2.10
  clone dmlguq456/TF_Restormer TF_Restormer eaefe1c
  venv envs/tfrestormer; torch_cu128 envs/tfrestormer 2.9.1
  uv pip install -q --python "$(py envs/tfrestormer)" -e "./$R/TF_Restormer[hub]" torch==2.9.1
  echo "tfrestormer ok"
fi
if want apollo; then   # Apollo (codec restoration, trained on music; CC BY-SA 4.0 weights)
  clone JusperLee/Apollo Apollo e84bcac
  venv envs/apollo; torch_new envs/apollo
  uv pip install -q --python "$(py envs/apollo)" numpy scipy soundfile huggingface_hub omegaconf torch==2.15.0
  echo "apollo ok"
fi
if want streamfm; then   # Stream.FM (sp-uhh, AGPL-3.0): 16 kHz flow-matching restoration
  clone sp-uhh/streamfm streamfm ab2700c
  venv envs/streamfm; torch_cu128 envs/streamfm 2.7.0
  grep -vE '^(torch|torchaudio)==' "$R/streamfm/requirements.txt" > work/candidates/streamfm_req.txt
  uv pip install -q --python "$(py envs/streamfm)" -r work/candidates/streamfm_req.txt torch==2.7.0
  if [ ! -d models/streamfm ]; then
    "$(py envs/streamfm)" -m gdown "https://drive.google.com/drive/folders/1u2QKjGAdxblQVV8-qmifSM9AwhT86LER" -O models/streamfm --folder
  fi
  echo "streamfm ok"
fi
if want unipase; then   # UniPASE (TASLP 2026, MIT): WavLM-based universal enhancement
  clone Xiaobin-Rong/unipase unipase 857b60a
  venv envs/unipase; torch_new envs/unipase
  uv pip install -q --python "$(py envs/unipase)" einops librosa omegaconf ptflops scipy soundfile tqdm huggingface_hub numpy torch==2.15.0
  echo "unipase ok"
fi
if want eval; then   # extra metrics in .venv: Distill-MOS, Whisper (content check for Hungarian)
  uv pip install -q --python "$(py .venv)" distillmos transformers rapidfuzz torch==2.15.0
  echo "eval ok"
fi
echo "candidates setup complete"
