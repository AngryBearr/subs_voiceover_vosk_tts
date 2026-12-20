#!/usr/bin/env bash
# Create the virtual environments (Linux, NVIDIA driver with CUDA 12.8+), from the repo root:
#   bash scripts/setup_envs.sh          # subs_env: runs every script of the repo
#   bash scripts/setup_envs.sh qwen     # optional stt_qwen_env: Qwen3-ASR / Qwen3-ForcedAligner, only for
#                                       # benchmarks (`--fuse ...,qwen3-asr-1.7b`, `--aligner qwen`);
#                                       # qwen-asr pins transformers 4.57
#   bash scripts/setup_envs.sh f5       # optional f5_env: ESpeech F5-TTS voice-over in the speakers' own voices
#                                       # (engine "f5"); reuses torch of subs_env, so create subs_env first
#   bash scripts/setup_envs.sh diarizen # optional diarizen_env: DiariZen v2 diarization ("diarizer": "diarizen-v2");
#                                       # its own torch 2.1 and pyannote 3.1 fork; weights CC BY-NC 4.0
#   bash scripts/setup_envs.sh xvoice   # optional xvoice_env: X-Voice makes Russian reference samples (stt.ru_samples)
#   bash scripts/setup_envs.sh emo      # optional emo_det_env: original-audio emotion detection (stt.emotions),
#                                       # Python 3.12, torch 2.11 CUDA 12.8 and pinned VoxParadox PCLM code
#   bash scripts/setup_envs.sh lava     # optional lava_env: LavaSR v2 widens the cloned voices of narrowband (old)
#                                       # seasons before the mix ("mix.widen"); CPU torch; code MIT, weights Apache-2.0
# An environment that already exists is kept and only brought up to date (run again after `git pull`).
# Everything in one go (checks, models, keys, self-test): bash scripts/install.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_HTTP_TIMEOUT=300
targets=("${@:-main}")
targets=(${targets[*]})

has() { [[ " ${targets[*]} " == *" $1 "* ]]; }
venv() { [ -x "$1/bin/python" ] || uv venv "$1" --python "$2"; }  # keep an existing environment

if has main; then
  venv subs_env 3.12
  VIRTUAL_ENV=$PWD/subs_env uv pip install --index-strategy unsafe-best-match \
    -r requirements.txt --override overrides-onnxruntime.txt
  # ffmpeg for tempo stretching, muxing and audio conversion: the imageio-ffmpeg binary, on PATH in subs_env
  # Brouhaha (room clarity C50 for stt/donor_qc.py): no release on PyPI and its own pins are older than
  # pyannote.audio 4, so a fixed commit without dependencies (everything it imports is already in subs_env)
  VIRTUAL_ENV=$PWD/subs_env uv pip install --no-deps \
    "brouhaha @ git+https://github.com/marianne-m/brouhaha-vad.git@9132cbe62ac78f90abdbc21bcf6ec6cfe9bb4891"
  # A link relative to subs_env/bin: subs_env itself is a link into the shared folder, and a path through the
  # checkout it was created from would break when that worktree is deleted
  ffmpeg_exe="$(subs_env/bin/python -c 'import imageio_ffmpeg, os; print(os.path.realpath(imageio_ffmpeg.get_ffmpeg_exe()))')"
  ln -sfn "$(realpath --relative-to="$(cd subs_env/bin && pwd -P)" "$ffmpeg_exe")" subs_env/bin/ffmpeg
  subs_env/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
fi

if has qwen; then
  venv stt_qwen_env 3.12
  VIRTUAL_ENV=$PWD/stt_qwen_env uv pip install --index-strategy unsafe-best-match -r requirements-stt-qwen.txt
fi

if has f5; then
  venv f5_env 3.12
  # torch, torchaudio and the rest of subs_env are visible to f5_env; its own packages win
  [ -d subs_env/lib/python3.12/site-packages ] || { echo "Create subs_env first: bash scripts/setup_envs.sh" >&2; exit 1; }
  subs_site="$(cd subs_env/lib/python3.12/site-packages && pwd -P)"
  printf '%s\n' "$subs_site" > f5_env/lib/python3.12/site-packages/subs_env.pth
  VIRTUAL_ENV=$PWD/f5_env uv pip install f5-tts==1.1.22 --override overrides-f5.txt
  f5_env/bin/python -c "import f5_tts, torch; print('f5-tts ok, CUDA:', torch.cuda.is_available())"
fi

if has lava; then
  venv lava_env 3.12
  VIRTUAL_ENV=$PWD/lava_env uv pip install -r requirements-lava.txt
  # its own pyproject names vocos by branch; the pinned commit of requirements-lava.txt is that branch
  VIRTUAL_ENV=$PWD/lava_env uv pip install --no-deps "LavaSR @ git+https://github.com/ysharma3501/LavaSR.git@33ac040892519c1bb4aed7eb32e79af51cc29e2a"
  lava_env/bin/python -c "import LavaSR; print('LavaSR ok')"
fi

if has xvoice; then
  # optional xvoice_env: X-Voice (cross-lingual cloning, weights CC-BY-NC) makes the Russian reference samples
  # (stt.ru_samples); the system library espeak-ng is used by phonemizer
  venv xvoice_env 3.11
  VIRTUAL_ENV=$PWD/xvoice_env uv pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  xvoice_commit=817bcdd9f8173eb01c7d5c895858b1d93780d9d0
  if [ ! -d models/X-Voice ]; then
    git clone https://github.com/sunnyxrxrx/X-Voice models/X-Voice
  fi
  if [ "$(git -C models/X-Voice rev-parse HEAD 2>/dev/null || true)" != "$xvoice_commit" ]; then
    if [ -n "$(git -C models/X-Voice status --porcelain 2>/dev/null || true)" ]; then
      echo "setup_envs: models/X-Voice has local changes; expected commit $xvoice_commit" >&2
      exit 1
    fi
    git -C models/X-Voice checkout "$xvoice_commit" || {
      git -C models/X-Voice fetch origin "$xvoice_commit"
      git -C models/X-Voice checkout "$xvoice_commit"
    }
  fi
  VIRTUAL_ENV=$PWD/xvoice_env uv pip install -e models/X-Voice
  VIRTUAL_ENV=$PWD/xvoice_env uv pip install "pyarrow<20"
  xvoice_env/bin/python -c "import x_voice, torch; print('X-Voice ok, CUDA:', torch.cuda.is_available())"
fi

if has emo; then
  venv emo_det_env 3.12
  VIRTUAL_ENV=$PWD/emo_det_env uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu128
  # Keep the CUDA builds selected above when resolving the detector's dependencies.
  VIRTUAL_ENV=$PWD/emo_det_env uv pip install -r requirements-emo-det.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" "torchaudio==2.11.0+cu128"
  voxparadox_commit=2fed89d6e082264e6b4e569d44bff8cfad0d626a
  if [ ! -d models/voxparadox ]; then
    git clone https://github.com/ihp-lab/VoxParadox models/voxparadox
  fi
  if [ "$(git -C models/voxparadox rev-parse HEAD 2>/dev/null || true)" != "$voxparadox_commit" ]; then
    if [ -n "$(git -C models/voxparadox status --porcelain 2>/dev/null || true)" ]; then
      echo "setup_envs: models/voxparadox has local changes; expected commit $voxparadox_commit" >&2
      exit 1
    fi
    git -C models/voxparadox checkout "$voxparadox_commit" || {
      git -C models/voxparadox fetch origin "$voxparadox_commit"
      git -C models/voxparadox checkout "$voxparadox_commit"
    }
  fi
  # The detector's Hugging Face models are not downloaded here: the first run fetches them (about 37 GB) into the
  # shared HF cache unless they are cached already (HF_HUB_OFFLINE=1 keeps a run offline):
  #   emotion2vec/emotion2vec_plus_base, MIT/ast-finetuned-audioset-10-10-0.4593,
  #   Qwen/Qwen2.5-Omni-7B, IHP-Lab/Qwen2-Audio_PCLM_DPO
  emo_det_env/bin/python -c "import torch, transformers, funasr, bitsandbytes, parselmouth; print('Emotion detector ok')"
fi

if has diarizen; then
  repo=models/diarizen/repo
  if [ ! -d "$repo" ]; then
    git clone --recursive https://github.com/BUTSpeechFIT/DiariZen.git "$repo"
    git -C "$repo" checkout 844f5555b0a98acd0931511fc641a8c5b8ba92c7  # the version tested on Survivor (27.10.2026)
    git -C "$repo" submodule update --init
  fi
  venv diarizen_env 3.10
  export VIRTUAL_ENV=$PWD/diarizen_env
  uv pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu121
  uv pip install -r "$repo/requirements.txt" -c "$repo/constraints.txt"
  uv pip install -e "$repo" -e "$repo/pyannote-audio" -c "$repo/constraints.txt"
  uv pip install av nvidia-ml-py -c "$repo/constraints.txt"  # stt.audio and stt.gpu in the worker
  unset VIRTUAL_ENV
  diarizen_env/bin/python -c "import diarizen, torch; print('DiariZen ok, CUDA:', torch.cuda.is_available())"
fi
