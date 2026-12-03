#!/bin/bash
# Creates the Python environments with uv (https://docs.astral.sh/uv/).
#   ./setup.sh          main pipeline + control panel: .venv (ffmpeg, evaluation, Flask, WPE), envs/sidon, envs/dfn
#   ./setup.sh --all    also envs/clearvoice (ClearerVoice SE/SR, speaker separation), envs/sep (RoFormer / UVR de-reverb),
#                       envs/resemble, envs/vf, envs/dsidon2 (DialogueSidon2) and envs/lavasr (LavaSR)
# Each tool gets its own venv because their dependency pins conflict. Python 3.11, PyTorch 2.15.0 + CUDA 13.2
# (needs an NVIDIA driver >= 580). torchaudio ends at 2.11.1 and comes from PyPI.
# envs/dfn stays on PyTorch 2.5.1 + CUDA 12.4: deepfilternet 0.5.6 (its last release) imports torchaudio.backend,
# which torchaudio removed.
set -e
cd "$(dirname "$0")"
pyenv() { if [ -x "$1/Scripts/python.exe" ]; then echo "$1/Scripts/python.exe"; else echo "$1/bin/python"; fi; }
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.uvpython}"
TORCH_VER=2.15.0; TORCH_IDX=https://download.pytorch.org/whl/cu132; TORCHAUDIO_VER=2.11.1

torch_install() {  # torch_install <dir> [extra uv args]
  local py; py="$(pyenv "$1")"; shift
  if [ "$TORCH_VER" = 2.5.1 ]; then
    uv pip install --python "$py" "$@" torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  else
    uv pip install --python "$py" "$@" "torch==$TORCH_VER" --index-url "$TORCH_IDX"
    uv pip install --python "$py" "$@" --no-deps "torchaudio==$TORCHAUDIO_VER"
  fi
}

mkenv() {  # mkenv <dir> <packages...>
  local dir="$1"; shift
  [ -d "$dir" ] || uv venv --python 3.11 "$dir"
  torch_install "$dir"
  [ $# -eq 0 ] || uv pip install --python "$(pyenv "$dir")" "$@" "torch==$TORCH_VER"
}

mkenv .venv imageio-ffmpeg numpy scipy soundfile librosa pyloudnorm matplotlib torchmetrics onnxruntime requests flask nara_wpe
mkenv envs/sidon "transformers==5.25.0" huggingface_hub soundfile numpy
TORCH_VER=2.5.1 mkenv envs/dfn "deepfilternet==0.5.6" soundfile "numpy<2"

if [ "$1" = "--all" ]; then
  # resemble-enhance pins deepspeed (training only, no Windows build) -> install without deps
  mkenv envs/resemble "numpy<2" "librosa==0.10.1" soundfile scipy omegaconf resampy tqdm rich matplotlib pandas celluloid tabulate ptflops huggingface_hub
  uv pip install --python "$(pyenv envs/resemble)" --no-deps resemble-enhance==0.0.1

  mkenv envs/clearvoice "clearvoice==0.1.2" scipy imageio-ffmpeg
  torch_install envs/clearvoice --reinstall-package torch --reinstall-package torchaudio
  # clearvoice 0.1.2 bug: MossFormer2_SR_48K crashes for batch size 1 (squeeze() drops the batch dim)
  DB="$(find envs/clearvoice -path '*clearvoice/utils/decode_batch.py' | head -1)"
  sed -i 's/outputs = generator_output\.squeeze()/outputs = generator_output.reshape(b, -1)/' "$DB"

  mkenv envs/vf voicefixer soundfile

  # DialogueSidon2 (2-speaker separation + restoration): its torch.export programs need torch 2.8.0 exactly.
  # Weights (CC BY-NC 4.0) download into models/dsidon2 on first run of experiments/dialoguesidon2_run.py.
  [ -d envs/dsidon2 ] || uv venv --python 3.11 envs/dsidon2
  uv pip install --python "$(pyenv envs/dsidon2)" torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$(pyenv envs/dsidon2)" huggingface_hub soundfile numpy scipy torch==2.8.0

  # LavaSR v2 bandwidth extension (Apache-2.0; panel step 'LavaSR' and DialogueSidon2's LavaSR option).
  # Weights download from Hugging Face on first run of scripts/lavasr_enhance.py.
  mkenv envs/lavasr "lavasr @ git+https://github.com/ysharma3501/LavaSR.git@33ac040892519c1bb4aed7eb32e79af51cc29e2a" huggingface_hub scipy soundfile

  # audio-separator (RoFormer / UVR de-reverb) shells out to `ffmpeg`: put a copy next to its executables
  mkenv envs/sep "audio-separator[gpu]"
  FFBIN="$("$(pyenv .venv)" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
  if [ -d envs/sep/Scripts ]; then cp "$FFBIN" envs/sep/Scripts/ffmpeg.exe; else cp "$FFBIN" envs/sep/bin/ffmpeg; fi
fi
echo "setup complete"
