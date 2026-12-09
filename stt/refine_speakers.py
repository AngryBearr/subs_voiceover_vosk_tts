"""Speaker refinement after diarization: re-assign turns that sound clearly like another speaker.

pyannote clusters sliding-window embeddings of a small model (WeSpeaker ResNet34). Here every
turn gets one embedding of a stronger model (WeSpeaker ResNet293), every speaker a centroid of
its longer turns, and a turn that is clearly (``margin``) closer to another speaker's centroid
moves there; speakers whose centroids are near-identical (``merge``) become one. Two passes.

Australian Survivor S10, all 24 episodes, 1300 lines with an SDH speaker label (mostly
off-screen or unclear voices), exclusive turns (what words are labelled by): lines on their
person's main speaker 63.6% -> 68.8% (margin 0.1; 68.9% at 0.05), ~17 s per episode.
VoxConverse: DER 11.87% -> 11.43%. Splitting speakers whose turns cluster into clearly different
voices (average linkage, similarity below 0.2-0.5) did not pay: fewer merged people (151 -> 126),
but fewer lines on their person's main speaker (65.3-67.5%), since one person's narration and
on-location voice split too.

    subs_env/bin/python -m stt.refine_speakers bench --data output/stt_bench/diar_voxconverse \\
        --hyp output/stt_bench/diar_voxconverse/hyp/pyannote-community-1 --models resnet293,pyannote
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger("stt.refine_speakers")

RATE = 16_000
# WeSpeaker checkpoints loaded into pyannote's PyTorch port of the same architecture
WESPEAKER: dict[str, tuple[str, str]] = {
    "resnet293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "WeSpeakerResNet293"),
    # fine-tuned on Survivor speech (docs/experiments.md); the weights live under models/, not in git
    "resnet293-ft": ("local:models/speaker/resnet293-ft/avg_model.pt", "WeSpeakerResNet293"),
    # the voice prints of the line-gender classifier (stt.line_gender): a later fine-tune on audited data, public
    "resnet293-gender": ("AngryBear9019/survivor-gender-resnet293@2634450d433785c26fc03ecc0a1bb09cf10679dd",
                         "WeSpeakerResNet293"),
}
# Where downloadable weights can be fetched once: (repo, pinned revision)
HUB_WEIGHTS: dict[str, tuple[str, str]] = {
    "resnet293-ft": ("AngryBear9019/wespeaker-resnet293-survivor-ft", "cc49938a801fa6a3b2a9a2ce78f0ca3e537567fe"),
    "samresnet100": ("bzikst/voxblink2_samresnet100_ft", "c6d82a1706f3b6ca214a41dcbdf8d35012e741b6"),
}
# Models of ``HUB_WEIGHTS`` whose loader fetches the weights from HF on first use (``resnet293-ft`` is opt-in instead).
AUTO_FETCH_MODELS: frozenset[str] = frozenset({"samresnet100"})

# ReDimNet2 (PalabraAI, MIT, torch.hub, pinned commit; weights of the v1.0.0 release): B6 0.29 / 0.52 / 0.99% EER on
# VoxCeleb1-O/E/H with 12M parameters (WeSpeaker ResNet293: ~0.45 / 0.66 / 1.18%, 28M)
REDIMNET2_REPO = "PalabraAI/redimnet2:c5bbe0b76e37df698c403f8844e41304ceab6307"  # the vb2 weights need code after v1.0.0
REDIMNET2: dict[str, dict[str, str]] = {
    "redimnet2-b6": {"model_name": "b6", "train_type": "lm"},  # VoxCeleb2
    "redimnet2-b6-vb2": {"model_name": "b6", "train_type": "lm", "dataset": "vb2+vox2_v0"},  # + VoxBlink2
}

# ReDimNet2+ (lab260, weights Apache-2.0, code MIT): the ReDimNet2-B6 backbone fine-tuned for codec and channel shift
# (VoxCeleb1-O 0.35% EER, a 26-condition codec stress test 1.99% vs 7.21% for the public ReDimNet2). Not in git: its code
# (github.com/lab260ru/redimnet2-plus) and weights (huggingface.co/lab260/redimnet2-plus) under models/speaker/redimnet2-plus/
REDIMNET2_PLUS_DIR = "models/speaker/redimnet2-plus"
REDIMNET2_PLUS_FT = "models/speaker/redimnet2-plus-ft/avg_model.pt"  # fine-tuned on Survivor (scripts/speaker_training)
_REDIMNET2_TUNED = re.compile(r"redimnet2-plus-ft\d*")  # redimnet2-plus-ft2 ...: models/speaker/<name>/avg_model.pt

# WeSpeaker SimAM-ResNet100 (VoxBlink2 pretrain + VoxCeleb2 fine-tune, 50.2M, 256-d): self-contained Apache-2.0
# backbone in stt/_samresnet.py, weights downloaded once from Hugging Face (pinned commit).
SAMRESNET100_REPO = "bzikst/voxblink2_samresnet100_ft@c6d82a1706f3b6ca214a41dcbdf8d35012e741b6"

# AntResearch/AntSpeaker MECT-B2 (VoxCeleb2 + VoxBlink2, 9.57M, 192-d, CC-BY-NC-SA-4.0, non-commercial only):
# optional model kept outside git under models/speaker/mect-b2-vb2/{repo,mect_b2_vb2.pt} (never vendored due to
# ShareAlike; tested with AntResearch/AntSpeaker commit 78fa786).
MECT_B2_DIR = "models/speaker/mect-b2-vb2"
MIN_FBANK_SAMPLES = int(0.2 * RATE)  # pad ultra-short inputs to >=0.2 s so CMN never collapses a 1-frame tensor to zeros
_SHA16_CACHE: dict[tuple[str, int, int], str] = {}

# Extra single-model names beyond WESPEAKER and REDIMNET2 (used for CLI validation and help text).
EXTRA_EMBEDDERS: tuple[str, ...] = ("samresnet100", "mect-b2-vb2", "redimnet2-plus")
EMBEDDER_NAMES: tuple[str, ...] = ("pyannote", *WESPEAKER, *REDIMNET2, *EXTRA_EMBEDDERS)


def redimnet2_tuned_weights(name: str) -> str:
    return f"models/speaker/{name}/avg_model.pt"


def split_ensemble(name: str) -> list[str]:
    """Split a model name on ``+`` into component model names (length 1 for a single model)."""
    if "+" not in name:
        return [name]
    parts = name.split("+")
    if len(parts) < 2 or any(not p or p != p.strip() for p in parts):
        raise ValueError(f"Invalid speaker ensemble name: {name!r}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"Duplicate component in speaker ensemble: {name!r}")
    return parts


def is_single_embedder(name: str) -> bool:
    """Whether ``name`` is a recognised single speaker embedding backend."""
    return (name in WESPEAKER or name in REDIMNET2 or name in EXTRA_EMBEDDERS
            or name == "pyannote" or bool(_REDIMNET2_TUNED.fullmatch(name)))


def valid_embedder_name(name: str, *, allow_none: bool = False) -> bool:
    """Whether ``name`` is a valid single model or ``+``-joined ensemble (or ``"none"`` when ``allow_none``)."""
    if allow_none and name == "none":
        return True
    try:
        parts = split_ensemble(name)
    except ValueError:
        return False
    return all(is_single_embedder(part) for part in parts)

Embed = Callable[[np.ndarray], np.ndarray]


def runtime_checkpoint() -> Path | None:
    """Optional process-local fine-tuned backbone; never changes the production model.

    Applies wherever ``resnet293-ft`` is configured (``speaker_refine``, ``word_speakers``, ``season_voices``)."""
    value = os.environ.get("STT_SPEAKER_CHECKPOINT")
    if not value:
        return None
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not a speaker checkpoint: {path}")
    return path


def _file_sha16(path: Path) -> str:
    """Short sha256 prefix of ``path``, memoised by ``(path, mtime_ns, size)`` to avoid re-reading checkpoints."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _SHA16_CACHE.get(key)
    if cached is None:
        cached = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        _SHA16_CACHE[key] = cached
    return cached


def model_cache_key(name: str) -> str:
    """Keep default cache names; isolate runtime/local checkpoints by content and compose ``+`` ensembles."""
    if "+" in name:
        return "+".join(model_cache_key(part) for part in split_ensemble(name))
    if name in ("resnet293-ft", "pyannote"):
        path = runtime_checkpoint()
        return f"{name}.{_file_sha16(path)}" if path else name
    if name == "mect-b2-vb2":
        ckpt = Path(__file__).resolve().parents[1] / MECT_B2_DIR / "mect_b2_vb2.pt"
        return f"{name}.{_file_sha16(ckpt)}" if ckpt.is_file() else name
    return name


def model_available(name: str) -> bool:
    """Whether ``name``'s weights are already present locally (or auto-fetched standard WeSpeaker/ReDimNet2)."""
    if "+" in name:
        try:
            parts = split_ensemble(name)
        except ValueError:
            return False
        return all(is_single_embedder(part) and model_available(part) for part in parts)
    if name == "resnet293-ft" and runtime_checkpoint() is not None:
        return True
    if name == "samresnet100":
        from huggingface_hub import try_to_load_from_cache

        repo_id, revision = HUB_WEIGHTS["samresnet100"]
        return isinstance(try_to_load_from_cache(repo_id, "avg_model.pt", revision=revision), str)
    if name == "mect-b2-vb2":
        root = Path(__file__).resolve().parents[1] / MECT_B2_DIR
        return (root / "repo").is_dir() and (root / "mect_b2_vb2.pt").is_file()
    if name == "redimnet2-plus" or _REDIMNET2_TUNED.fullmatch(name):
        root = Path(__file__).resolve().parents[1]
        base = (root / REDIMNET2_PLUS_DIR / "repo" / "weights" / "pytorch_model_fsdp.bin").exists()
        return base and (name == "redimnet2-plus" or (root / redimnet2_tuned_weights(name)).exists())
    repo = WESPEAKER.get(name, ("", ""))[0]
    return not repo.startswith("local:") or (Path(__file__).resolve().parents[1] / repo.removeprefix("local:")).exists()


def resolve_available_model(name: str, fallback: str = "resnet293", *, allow_none: bool = False) -> str:
    """Return ``name`` when ready locally, else drop unavailable ensemble parts or fall back to ``fallback``/``resnet293``.

    Invalid names are returned untouched so the CLI/loader rejects them loudly; ``"none"`` is never a fallback."""
    if not name or not valid_embedder_name(name, allow_none=allow_none):
        return name
    if name == "none":  # only reachable with allow_none=True
        return name
    for candidate in (name, fallback, "resnet293"):
        if not candidate or candidate == "none" or not valid_embedder_name(candidate, allow_none=False):
            continue
        present = [part for part in split_ensemble(candidate) if model_available(part)]
        if present:
            return "+".join(present)
    return "resnet293"


def download_model(name: str) -> Path:
    """Download the weights of a model from ``HUB_WEIGHTS``; returns their local path."""
    from huggingface_hub import hf_hub_download

    repo, revision = HUB_WEIGHTS[name]
    local_spec = WESPEAKER.get(name, ("", ""))[0]
    if local_spec.startswith("local:"):
        path = Path(__file__).resolve().parents[1] / local_spec.removeprefix("local:")
        path.parent.mkdir(parents=True, exist_ok=True)
        return Path(hf_hub_download(repo, path.name, revision=revision, local_dir=path.parent))
    return Path(hf_hub_download(repo, "avg_model.pt", revision=revision))


class WespeakerTorch:
    """A WeSpeaker model in pyannote's PyTorch port: 16 kHz audio -> unit embedding (~35 ms per turn).

    The ONNX exports run 3-8x slower on turns of changing length (cuDNN falls back per shape)."""

    def __init__(self, name: str, device: str = "cuda") -> None:
        import pyannote.audio.models.embedding.wespeaker as wespeaker
        import torch
        from huggingface_hub import hf_hub_download

        repo, klass = WESPEAKER[name]
        selected = runtime_checkpoint() if name == "resnet293-ft" else None
        if selected is not None:
            path = selected
        elif repo.startswith("local:"):
            path = Path(__file__).resolve().parents[1] / repo.removeprefix("local:")
            if not path.exists():
                raise FileNotFoundError(f"Speaker model {name}: {path} is missing (get it: stt.run --download-voice-model)")
        else:
            repo_id, _, revision = repo.partition("@")
            path = hf_hub_download(repo_id, "avg_model.pt", revision=revision or None)
        log.info("speaker weights loaded: model=%s path=%s sha256=%s", name, path,
                 hashlib.sha256(Path(path).read_bytes()).hexdigest())
        state = torch.load(path, map_location="cpu")
        model = getattr(wespeaker, klass)()
        model.resnet.load_state_dict({k: v for k, v in state.items() if not k.startswith("projection")})
        self.model = model.to(device).eval()
        self.device = device
        self._torch = torch

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None, None].to(self.device)
        with self._torch.inference_mode():
            vector = self.model(wav)[0].float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)

    def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
        """Unit embeddings (n, d) of equal-length windows (n, L)."""
        return _embed_batches(self, np.asarray(wavs, dtype=np.float32)[:, None], size)


class ReDimNet2Torch:
    """ReDimNet2 from torch.hub: 16 kHz audio -> unit embedding (192 values)."""

    def __init__(self, name: str, device: str = "cuda") -> None:
        import torch

        model = torch.hub.load(REDIMNET2_REPO, "redimnet2", pretrained=True, trust_repo=True, **REDIMNET2[name])
        self.model = model.to(device).eval()
        self.device = device
        self._torch = torch

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(self.device)
        with self._torch.inference_mode():
            vector = self.model(wav)[0].float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)

    def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
        """Unit embeddings (n, d) of equal-length windows (n, L)."""
        return _embed_batches(self, np.asarray(wavs, dtype=np.float32), size)


class ReDimNet2Plus:
    """ReDimNet2+ (``REDIMNET2_PLUS_DIR``): 16 kHz audio -> unit embedding (192 values); its own mel front end."""

    def __init__(self, device: str = "cuda", tuned: str | None = None) -> None:
        import torch

        root = Path(__file__).resolve().parents[1] / REDIMNET2_PLUS_DIR / "repo"
        weights = root / "weights" / "pytorch_model_fsdp.bin"
        if not weights.exists():
            raise FileNotFoundError(f"Speaker model redimnet2-plus: {weights} is missing (clone lab260ru/redimnet2-plus there)")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from asv.models.redimnet2 import ReDimNet2Encoder

        state = torch.load(weights, map_location="cpu", weights_only=True)
        prefix = "_orig_mod.encoder."
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        head = state["model.backbone.head.weight"]  # the shape tells the variant, as the authors' submission code reads it
        encoder = ReDimNet2Encoder("b6", pretrained=False,
                                   model_overrides={"out_channels": int(head.shape[0]), "return_2d_output": head.ndim == 4})
        encoder.load_state_dict(state, strict=True)
        if tuned:  # the encoder's own state dict, saved by scripts/speaker_training/train.py --backbone redimnet2-plus
            weights = Path(__file__).resolve().parents[1] / redimnet2_tuned_weights(tuned)
            encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        log.info("speaker weights loaded: model=%s path=%s sha256=%s", tuned or "redimnet2-plus", weights,
                 hashlib.sha256(weights.read_bytes()).hexdigest())
        self.encoder = encoder.to(device).eval()
        self.device = device
        self._torch = torch

    def model(self, wavs: Any) -> Any:
        return self.encoder(self.encoder.spec_frontend(wavs))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(self.device)
        with self._torch.inference_mode():
            vector = self.model(wav)[0].float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)

    def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
        """Unit embeddings (n, d) of equal-length windows (n, L)."""
        return _embed_batches(self, np.asarray(wavs, dtype=np.float32), size)


def _embed_batches(embedder: Any, wavs: np.ndarray, size: int) -> np.ndarray:
    """Run ``embedder.model`` over ``wavs`` in chunks of ``size``; rows are L2-normalised."""
    torch = embedder._torch
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(wavs), size):
            x = torch.from_numpy(np.ascontiguousarray(wavs[i:i + size])).to(embedder.device)
            chunks.append(embedder.model(x).float().cpu().numpy())
    vectors = np.concatenate(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


def _kaldi_fbank(
    audio: np.ndarray,
    *,
    num_mel_bins: int = 80,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    cmn: bool = True,
    transpose: bool = False,
    torch_mod: Any,
    kaldi_mod: Any,
) -> Any:
    """Compute 16 kHz Kaldi log-mel filterbanks, padding ultra-short inputs to ``MIN_FBANK_SAMPLES``."""
    if len(audio) < MIN_FBANK_SAMPLES:
        audio = np.pad(audio, (0, MIN_FBANK_SAMPLES - len(audio)))
    wf = torch_mod.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None] * (1 << 15)
    fb = kaldi_mod.fbank(
        wf,
        num_mel_bins=num_mel_bins,
        frame_length=frame_length,
        frame_shift=frame_shift,
        dither=0.0,
        energy_floor=0.0,
        window_type="hamming",
        sample_frequency=RATE,
    )
    if cmn:
        fb = fb - fb.mean(dim=0, keepdim=True)
    return fb.transpose(0, 1) if transpose else fb


def _embed_fbank_batches(embedder: Any, wavs: np.ndarray, size: int) -> np.ndarray:
    """Compute filterbanks chunk-by-chunk and run ``embedder.model`` over ``wavs``; rows are L2-normalised."""
    if not len(wavs):
        return np.zeros((0, 0), dtype=np.float32)
    torch = embedder._torch
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(wavs), size):
            feats = [embedder._fbank(w) for w in wavs[i:i + size]]
            x = torch.stack(feats).to(embedder.device)
            chunks.append(embedder.model(x).float().cpu().numpy())
    vectors = np.concatenate(chunks)
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


class WeSpeakerSimAMResNet100:
    """WeSpeaker ``voxblink2_samresnet100_ft`` (50.2M, 256-d): 16 kHz audio -> unit embedding."""

    def __init__(self, device: str = "cuda") -> None:
        import torch
        import torchaudio.compliance.kaldi as kaldi
        from huggingface_hub import hf_hub_download

        from stt._samresnet import SimAMResNet100ASP

        repo_id, revision = HUB_WEIGHTS["samresnet100"]
        path = Path(hf_hub_download(repo_id, "avg_model.pt", revision=revision))
        log.info("speaker weights loaded: model=samresnet100 path=%s sha256=%s", path,
                 hashlib.sha256(path.read_bytes()).hexdigest())
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k: v for k, v in state.items() if not k.startswith("projection")}
        model = SimAMResNet100ASP(embed_dim=256)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"samresnet100 state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        self.model = model.to(device).eval()
        self.device = device
        self._torch = torch
        self._kaldi = kaldi

    def _fbank(self, audio: np.ndarray) -> Any:
        return _kaldi_fbank(audio, cmn=True, transpose=False, torch_mod=self._torch, kaldi_mod=self._kaldi)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = self._fbank(audio).unsqueeze(0).to(self.device)
        with self._torch.inference_mode():
            vector = self.model(x)[0].float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)

    def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
        """Unit embeddings (n, 256) of equal-length windows (n, L)."""
        return _embed_fbank_batches(self, wavs, size)


class AntSpeakerMectB2:
    """AntResearch/AntSpeaker ``MECT-B2`` (9.57M, 192-d, CC-BY-NC-SA-4.0) loaded from ``MECT_B2_DIR``."""

    def __init__(self, device: str = "cuda") -> None:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        root = Path(__file__).resolve().parents[1] / MECT_B2_DIR
        repo = root / "repo"
        ckpt_path = root / "mect_b2_vb2.pt"
        if not repo.is_dir() or not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Speaker model mect-b2-vb2: {repo} or {ckpt_path} is missing "
                f"(clone AntResearch/AntSpeaker to {repo} and download mect_b2_vb2.pt to {ckpt_path})"
            )
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import antspeaker.models  # noqa: F401
        from antspeaker.utils.registry import create_model

        log.info("speaker weights loaded: model=mect-b2-vb2 path=%s sha256=%s", ckpt_path,
                 hashlib.sha256(ckpt_path.read_bytes()).hexdigest())
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.feat_cfg = ckpt["config"]["feature"]
        if int(self.feat_cfg["sampling_rate"]) != RATE:
            raise ValueError(f"mect-b2-vb2 expects sampling_rate={RATE}, got {self.feat_cfg['sampling_rate']!r}")
        model = create_model(ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"], strict=True)
        self.model = model.to(device).eval()
        self.device = device
        self._torch = torch
        self._kaldi = kaldi

    def _fbank(self, audio: np.ndarray) -> Any:
        # AntSpeaker VPR applies CMN internally and expects (D, T)
        return _kaldi_fbank(
            audio,
            num_mel_bins=int(self.feat_cfg["num_mel_bins"]),
            frame_length=float(self.feat_cfg["frame_length"]),
            frame_shift=float(self.feat_cfg["frame_shift"]),
            cmn=False,
            transpose=True,
            torch_mod=self._torch,
            kaldi_mod=self._kaldi,
        )

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = self._fbank(audio).unsqueeze(0).to(self.device)
        with self._torch.inference_mode():
            vector = self.model(x)[0].float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)

    def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
        """Unit embeddings (n, 192) of equal-length windows (n, L)."""
        return _embed_fbank_batches(self, wavs, size)


def _normalize_component(vec: np.ndarray, part: str) -> np.ndarray:
    """Validate finite, non-zero component embedding(s) before concatenating in an ensemble."""
    arr = np.asarray(vec, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"Ensemble component {part!r} returned non-finite embedding values")
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-9:
            raise ValueError(f"Ensemble component {part!r} returned zero-norm embedding")
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if (norms <= 1e-9).any():
        raise ValueError(f"Ensemble component {part!r} returned zero-norm embedding row")
    return arr / norms


class EnsembleEmbedder:
    """Concatenation of L2-normalised embeddings from multiple models (exact unweighted mean cosine)."""

    def __init__(self, parts: list[str], device: str = "cuda") -> None:
        self.parts = list(parts)
        self.embedders: list[Any] = [make_embedder(part, device) for part in parts]

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        vecs = [_normalize_component(embedder(audio), part) for part, embedder in zip(self.parts, self.embedders)]
        cat = np.concatenate(vecs, axis=-1)
        return cat / float(np.linalg.norm(cat))

    def batch(self, wavs: np.ndarray, size: int = 64) -> np.ndarray:
        """Unit embeddings (n, sum(d_i)) of equal-length windows (n, L)."""
        if not len(wavs):
            return np.zeros((0, 0), dtype=np.float32)
        blocks = []
        for part, embedder in zip(self.parts, self.embedders):
            if hasattr(embedder, "batch"):
                b = embedder.batch(wavs, size=size)
            else:
                b = np.stack([np.asarray(embedder(w), dtype=np.float32) for w in wavs])
            blocks.append(_normalize_component(b, part))
        cat = np.concatenate(blocks, axis=1)
        return cat / np.linalg.norm(cat, axis=1, keepdims=True)


def make_embedder(name: str, device: str = "cuda") -> Embed:
    if "+" in name:
        parts = split_ensemble(name)
        for part in parts:
            if not is_single_embedder(part):
                raise ValueError(f"Unknown speaker model {part!r} in ensemble {name!r}")
        return EnsembleEmbedder(parts, device)
    if name == "samresnet100":
        return WeSpeakerSimAMResNet100(device)
    if name == "mect-b2-vb2":
        return AntSpeakerMectB2(device)
    if name in REDIMNET2:
        return ReDimNet2Torch(name, device)
    if name == "redimnet2-plus" or _REDIMNET2_TUNED.fullmatch(name):
        return ReDimNet2Plus(device, tuned=None if name == "redimnet2-plus" else name)
    if name == "pyannote":
        from stt.voice_bank import SegmentEmbedder

        embedder = SegmentEmbedder(device)
        return lambda audio: embedder(audio, RATE)
    if name not in WESPEAKER:
        raise ValueError(f"Unknown speaker model: {name!r}")
    return WespeakerTorch(name, device)


def _overlapping(turns: list[dict[str, Any]]) -> list[bool]:
    """Whether each turn overlaps another speaker's turn (two voices: no clean embedding)."""
    order = sorted(range(len(turns)), key=lambda i: turns[i]["start"])
    flags = [False] * len(turns)
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if turns[j]["start"] >= turns[i]["end"]:
                break
            if turns[j]["speaker"] != turns[i]["speaker"]:
                flags[i] = flags[j] = True
    return flags


def turn_embedder(audio: np.ndarray, embed: Embed) -> Callable[[dict[str, Any]], np.ndarray]:
    """Embedding of a turn of ``audio`` (16 kHz), computed once per (start, end)."""
    cache: dict[tuple[float, float], np.ndarray] = {}

    def of(turn: dict[str, Any]) -> np.ndarray:
        key = (round(turn["start"], 3), round(turn["end"], 3))
        if key not in cache:
            cache[key] = embed(audio[int(turn["start"] * RATE):int(turn["end"] * RATE)])
        return cache[key]

    return of


def refine_turns(turns: list[dict[str, Any]], embed_turn: Callable[[dict[str, Any]], np.ndarray], *,
                 margin: float = 0.1, merge: float | None = None, min_turn: float = 0.5, min_anchor: float = 1.5,
                 passes: int = 2) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Turns with refined speakers, and counts of moved turns / merged speakers."""
    turns = [dict(t) for t in turns]
    overlap = _overlapping(turns)
    vectors = {i: embed_turn(t) for i, t in enumerate(turns) if not overlap[i] and t["end"] - t["start"] >= min_turn}
    stats = {"moved": 0, "merged": 0, "embedded": len(vectors)}
    for _ in range(passes):
        centroids: dict[str, np.ndarray] = {}
        for speaker in {t["speaker"] for t in turns}:
            anchors = [(vectors[i], turns[i]["end"] - turns[i]["start"]) for i in vectors
                       if turns[i]["speaker"] == speaker and turns[i]["end"] - turns[i]["start"] >= min_anchor]
            if anchors:
                mean = sum(v * w for v, w in anchors)
                centroids[speaker] = mean / (np.linalg.norm(mean) + 1e-9)
        if merge is not None:  # near-identical speakers become one (the one with more speech keeps its name)
            speech = {s: sum(t["end"] - t["start"] for t in turns if t["speaker"] == s) for s in centroids}
            for a in sorted(centroids, key=lambda s: -speech[s]):
                for b in list(centroids):
                    if b != a and a in centroids and b in centroids and float(centroids[a] @ centroids[b]) >= merge:
                        for t in turns:
                            if t["speaker"] == b:
                                t["speaker"] = a
                        del centroids[b]
                        stats["merged"] += 1
        if len(centroids) < 2:
            break
        moved = 0
        for i, vector in vectors.items():
            current = turns[i]["speaker"]
            sims = {s: float(vector @ c) for s, c in centroids.items()}
            best = max(sims, key=lambda s: sims[s])
            if best != current and sims[best] - sims.get(current, -1.0) >= margin:
                turns[i]["speaker"] = best
                moved += 1
        stats["moved"] += moved
        if not moved:
            break
    return turns, stats


CANNOT_LINK = 1e9  # distance of two turns heard at once: no average over a cluster brings it below a threshold


def regroup_turns(turns: list[dict[str, Any]], embed_turn: Callable[[dict[str, Any]], np.ndarray], *,
                  diar_bonus: float = 0.12, distance_threshold: float = 0.65, min_cluster_s: float = 12.0,
                  min_turn_s: float = 0.6, overlap_cannot_link_s: float = 0.2,
                  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cluster the turns again by voice (average linkage), keeping the diarizer's labels as a soft hint.

    Distance between two turns: ``1 - cos - diar_bonus * same_diarizer_speaker`` (clipped to [0, 2]); turns that
    overlap in time by more than ``overlap_cannot_link_s`` are two voices and never join (``CANNOT_LINK``, far above
    any threshold even after averaging). Clusters with less than ``min_cluster_s`` seconds of speech join the closest
    larger one they do not overlap (none such: they stay apart); turns shorter than ``min_turn_s`` or without a usable
    embedding follow the new cluster most of their old speaker's speech went to. Labels are renumbered
    ``SPEAKER_00``, ``SPEAKER_01``, ... by speech, longest first.

    Ten Survivor episodes (S51/S50/S48/S20): B-cubed F1 +3.5..+19.4%; an anime (Death Note): -8%, so it is off by
    default. With one usable turn or none the turns come back unchanged.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    turns = [dict(t) for t in turns]
    before = len({t["speaker"] for t in turns})
    meta: dict[str, Any] = {"regrouped": False, "before_speakers": before, "after_speakers": before,
                            "diar_bonus": diar_bonus, "distance_threshold": distance_threshold,
                            "min_cluster_s": min_cluster_s}
    usable: list[int] = []
    raw_vectors: list[np.ndarray] = []
    for i, t in enumerate(turns):
        if t["end"] - t["start"] < min_turn_s:
            continue
        vec = np.asarray(embed_turn(t), dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec)) if vec.size and np.all(np.isfinite(vec)) else 0.0
        if not np.isfinite(norm) or norm <= 1e-9:  # silence or a broken clip: placed like a short turn
            continue
        usable.append(i)
        raw_vectors.append(vec / norm)
    if len(usable) <= 1:
        return turns, meta
    vectors = np.stack(raw_vectors)
    starts = np.array([turns[i]["start"] for i in usable], dtype=np.float64)
    ends = np.array([turns[i]["end"] for i in usable], dtype=np.float64)
    diar = np.array([turns[i]["speaker"] for i in usable], dtype=object)
    same_diar = (diar[:, None] == diar[None, :]).astype(np.float64)
    distance = np.clip(1.0 - vectors @ vectors.T - diar_bonus * same_diar, 0.0, 2.0)
    overlap = np.minimum(ends[:, None], ends[None, :]) - np.maximum(starts[:, None], starts[None, :])
    conflict = overlap > overlap_cannot_link_s
    np.fill_diagonal(conflict, False)
    distance = (distance + distance.T) / 2.0
    distance[conflict] = CANNOT_LINK  # two voices at once: cannot-link
    np.fill_diagonal(distance, 0.0)
    labels = fcluster(linkage(squareform(distance, checks=False), method="average"),
                      t=distance_threshold, criterion="distance")

    durations = ends - starts
    speech: dict[int, float] = {}
    for label, d in zip(labels, durations):
        speech[int(label)] = speech.get(int(label), 0.0) + float(d)

    def centroid(label: int) -> np.ndarray:
        mask = labels == label
        mean = (vectors[mask] * durations[mask, None]).sum(axis=0)
        return mean / (np.linalg.norm(mean) + 1e-9)

    def clashes(a: int, b: int) -> bool:
        return bool(conflict[np.ix_(labels == a, labels == b)].any())

    large = [c for c in speech if speech[c] >= min_cluster_s]
    kept_apart = 0
    if large:
        anchors = {c: centroid(c) for c in large}
        for small in [c for c in speech if speech[c] < min_cluster_s]:
            options = [c for c in large if not clashes(small, c)]
            if not options:  # it talks over every larger voice: its own speaker
                kept_apart += 1
                continue
            vec = centroid(small)
            target = max(options, key=lambda c: (float(vec @ anchors[c]), -c))
            labels[labels == small] = target
    meta["small_kept_apart"] = kept_apart
    new_of = {i: int(label) for i, label in zip(usable, labels)}

    # short turns: the new cluster most of their old diarizer speaker's speech went to
    share: dict[str, dict[int, float]] = {}
    for i, label in new_of.items():
        votes = share.setdefault(turns[i]["speaker"], {})
        votes[label] = votes.get(label, 0.0) + turns[i]["end"] - turns[i]["start"]
    remaining = sorted({int(c) for c in labels})
    fallback = max(remaining, key=lambda c: (float(durations[labels == c].sum()), -c))
    for i, t in enumerate(turns):
        if i not in new_of:
            votes = share.get(t["speaker"])
            new_of[i] = max(votes, key=lambda c: (votes[c], -c)) if votes else fallback

    totals: dict[int, float] = {}
    for i, label in new_of.items():
        totals[label] = totals.get(label, 0.0) + turns[i]["end"] - turns[i]["start"]
    order = sorted(totals, key=lambda c: (-totals[c], min(turns[i]["start"] for i, lb in new_of.items() if lb == c)))
    names = {c: f"SPEAKER_{k:02d}" for k, c in enumerate(order)}
    for i, t in enumerate(turns):
        t["speaker"] = names[new_of[i]]
    meta.update(regrouped=True, after_speakers=len(names))
    return turns, meta


def refine_diarization(audio: np.ndarray, diarization: dict[str, Any], model: str, margin: float,
                       device: str = "cuda", regroup: bool = False) -> dict[str, Any]:
    """The diarization with refined speakers in its turns and exclusive turns (same embeddings cache).

    ``regroup``: cluster the turns again first (``regroup_turns``). The cluster prints (``embeddings``) of the input
    describe its old speakers, so they are dropped: ``stt.worker prints`` computes them again on this output."""
    embed_turn = turn_embedder(audio, make_embedder(model, device))
    source_turns = diarization["turns"]
    source_exclusive = diarization.get("exclusive") or []
    regroup_meta: dict[str, Any] | None = None
    if regroup:
        source_turns, regroup_meta = regroup_turns(source_turns, embed_turn)
        if source_exclusive and regroup_meta.get("regrouped"):
            source_exclusive = _relabel_like(source_exclusive, diarization["turns"], source_turns)
    turns, stats = refine_turns(source_turns, embed_turn, margin=margin)
    exclusive, stats_x = refine_turns(source_exclusive, embed_turn, margin=margin)
    refined: dict[str, Any] = {"model": model, "margin": margin, "regroup": bool(regroup),
                               "moved_turns": stats["moved"], "moved_exclusive": stats_x["moved"]}
    if regroup_meta is not None:
        refined["regroup_stats"] = regroup_meta
    out = {k: v for k, v in diarization.items() if k not in ("embeddings", "embeddings_source", "prints_s")}
    return {**out, "turns": turns, "exclusive": exclusive, "refined": refined}


def _relabel_like(exclusive: list[dict[str, Any]], old_turns: list[dict[str, Any]],
                  new_turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclusive turns under the regrouped labels: each takes the new label of the regular turn of its old speaker
    it overlaps most (else the new label most of its old speaker's speech went to). An old speaker with no regular
    turn keeps its label only when no regrouped speaker has it; else it gets a fresh ``SPEAKER_xx``."""
    votes: dict[str, dict[str, float]] = {}
    pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for old, new in zip(old_turns, new_turns):
        bucket = votes.setdefault(old["speaker"], {})
        bucket[new["speaker"]] = bucket.get(new["speaker"], 0.0) + old["end"] - old["start"]
        pairs.setdefault(old["speaker"], []).append((old, new))
    taken = {str(t["speaker"]) for t in new_turns}
    orphan: dict[str, str] = {}

    def fresh_label(old_speaker: str) -> str:
        if old_speaker not in orphan:
            if old_speaker not in taken:
                orphan[old_speaker] = old_speaker
            else:
                k = 0
                while f"SPEAKER_{k:02d}" in taken:
                    k += 1
                orphan[old_speaker] = f"SPEAKER_{k:02d}"
            taken.add(orphan[old_speaker])
        return orphan[old_speaker]

    out = []
    for turn in exclusive:
        best, best_overlap = None, 0.0
        for old, new in pairs.get(turn["speaker"], ()):
            ov = min(old["end"], turn["end"]) - max(old["start"], turn["start"])
            if ov > best_overlap:
                best, best_overlap = new["speaker"], ov
        if best is None:
            bucket = votes.get(turn["speaker"]) or {}
            best = max(sorted(bucket), key=lambda s: bucket[s]) if bucket else fresh_label(str(turn["speaker"]))
        out.append({**turn, "speaker": best})
    return out


def _der(ref: list[dict[str, Any]], hyp: list[dict[str, Any]], metric: Any) -> float:
    from pyannote.core import Annotation, Segment

    def annotation(turns: list[dict[str, Any]]) -> Any:
        out = Annotation()
        for i, t in enumerate(turns):
            if t["end"] > t["start"]:
                out[Segment(t["start"], t["end"]), i] = t["speaker"]
        return out

    return metric(annotation(ref), annotation(hyp))


def bench(data_dir: Path, hyp_dir: Path, models: list[str], margins: list[float], merges: list[float | None],
          device: str) -> list[dict[str, Any]]:
    import soundfile as sf
    from pyannote.metrics.diarization import DiarizationErrorRate

    files = json.loads((data_dir / "files.json").read_text(encoding="utf-8"))
    audio = {f["name"]: sf.read(str(data_dir / Path(f["wav"]).name), dtype="float32")[0] for f in files}
    hyps = {f["name"]: json.loads((hyp_dir / f"{f['name']}.json").read_text(encoding="utf-8"))["turns"] for f in files}
    rows = []
    base = DiarizationErrorRate(collar=0.25)
    for f in files:
        _der(f["turns"], hyps[f["name"]], base)
    rows.append({"model": "pyannote (as is)", "margin": None, "merge": None, **_components(base)})
    for model in models:
        embed = make_embedder(model, device)
        embedders = {f["name"]: turn_embedder(audio[f["name"]], embed) for f in files}
        for margin in margins:
            for merge in merges:
                metric = DiarizationErrorRate(collar=0.25)
                moved = merged = 0
                for f in files:
                    refined, stats = refine_turns(hyps[f["name"]], embedders[f["name"]], margin=margin, merge=merge)
                    moved += stats["moved"]
                    merged += stats["merged"]
                    _der(f["turns"], refined, metric)
                row = {"model": model, "margin": margin, "merge": merge, **_components(metric),
                       "moved": moved, "merged": merged}
                rows.append(row)
                log.info("%s", row)
    return rows


def sdh_score(spans: list[tuple[str, float, float]], turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Labelled lines on their person's main speaker (line accuracy, time purity), people merged."""
    from collections import Counter, defaultdict

    from stt.sdh_eval import _GENERIC

    lines: list[tuple[str, str, float]] = []  # (label, predicted speaker, seconds)
    for label, start, end in spans:
        if label in _GENERIC:
            continue
        cover: Counter[str] = Counter()
        for t in turns:
            overlap = min(end, t["end"]) - max(start, t["start"])
            if overlap > 0:
                cover[t["speaker"]] += overlap
        if cover:
            speaker, _ = cover.most_common(1)[0]
            lines.append((label, speaker, end - start))
    by_label: dict[str, Counter[str]] = defaultdict(Counter)
    for label, speaker, seconds in lines:
        by_label[label][speaker] += seconds
    main = {label: c.most_common(1)[0][0] for label, c in by_label.items()}
    owners = Counter(main.values())
    return {"lines": len(lines), "correct": sum(main[label] == speaker for label, speaker, _ in lines),
            "people": len(main), "merged": sum(1 for label in main if owners[main[label]] > 1)}


BENCH_STREAM = "audio.stream.json"  # the audio stream an ``sdh_bench`` audio.wav was decoded from


def _bench_stream(folder: Path) -> int:
    """The audio stream of ``folder/audio.wav`` (``BENCH_STREAM``); 0 for a copy from before it was recorded."""
    try:
        recorded = json.loads((folder / BENCH_STREAM).read_text(encoding="utf-8"))
        return int(recorded.get("audio_stream") or 0) if isinstance(recorded, dict) else -1
    except FileNotFoundError:
        return 0
    except (OSError, ValueError, TypeError):
        return -1  # unreadable: of unknown audio


def sdh_bench(media: list[Path], cache: Path, models: list[str], margins: list[float], device: str,
              which: str = "turns", language: str | None = None) -> dict[str, dict[str, int]]:
    """Per variant, summed over episodes: labelled lines on their person's main speaker, people merged.
    ``language``: decode the audio stream in that language (a video with a dub first); the cached ``audio.wav``
    remembers its stream (``audio.stream.json``; none is the first) and is decoded again, its diarization made
    again, when the stream changes."""
    from stt.audio import audio_stream_index, load_audio, read_wav, save_wav
    from stt.diarize import create_diarizer
    from stt.sdh_eval import labelled_spans

    diarizer = None
    episodes = []
    for path in media:
        srt = path.with_name(path.stem + "_synced.srt")
        if not srt.exists():
            srt = path.with_suffix(".srt")
        folder = cache / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        stream = audio_stream_index(path, language)
        if (folder / "audio.wav").exists() and _bench_stream(folder) != stream:
            log.info("%s: cached audio is of another audio stream: decoded again (a:%d)", path.stem, stream)
            (folder / "audio.wav").unlink()
            (folder / "diarization.json").unlink(missing_ok=True)
        if not (folder / "audio.wav").exists():
            save_wav(folder / "audio.wav", load_audio(path, sample_rate=RATE, channels=1, stream=stream))
            (folder / BENCH_STREAM).write_text(json.dumps({"audio_stream": stream}), encoding="utf-8")
        audio = read_wav(folder / "audio.wav")
        if not (folder / "diarization.json").exists():
            if diarizer is None:
                diarizer = create_diarizer("pyannote-community-1", device=device)
                diarizer.load()
            (folder / "diarization.json").write_text(json.dumps(diarizer.diarize(audio).to_dict()), encoding="utf-8")
        turns = json.loads((folder / "diarization.json").read_text(encoding="utf-8"))[which]
        episodes.append((path.stem, audio, turns, labelled_spans(srt)))
        log.info("%s: %d turns, %d labelled lines", path.stem, len(turns), len(episodes[-1][3]))
    totals: dict[str, dict[str, int]] = {}

    def add(variant: str, score: dict[str, Any]) -> None:
        total = totals.setdefault(variant, {"lines": 0, "correct": 0, "people": 0, "merged": 0, "moved": 0})
        for key in ("lines", "correct", "people", "merged"):
            total[key] += score[key]

    for name, _, turns, spans in episodes:
        add("pyannote (as is)", sdh_score(spans, turns))
    for model in models:
        embed = make_embedder(model, device)
        for name, audio, turns, spans in episodes:
            embed_turn = turn_embedder(audio, embed)
            for margin in margins:
                refined, stats = refine_turns(turns, embed_turn, margin=margin)
                variant = f"{model} margin {margin}"
                add(variant, sdh_score(spans, refined))
                totals[variant]["moved"] += stats["moved"]
    return totals


def _components(metric: Any) -> dict[str, float]:
    c = metric[:]
    return {"der": round(abs(metric), 4), "confusion": round(c["confusion"] / c["total"], 4),
            "missed": round(c["missed detection"] / c["total"], 4),
            "false_alarm": round(c["false alarm"] / c["total"], 4)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refine diarization speakers with a stronger speaker model")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="DER on VoxConverse before/after refinement")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--hyp", type=Path, required=True)
    b.add_argument("--models", default="resnet293,pyannote")
    b.add_argument("--margins", default="0.05,0.1,0.15")
    b.add_argument("--merges", default="none,0.8")
    b.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    d = sub.add_parser("sdh", help="Reality TV episodes: SDH speaker labels before/after refinement")
    d.add_argument("media", nargs="+", help="Episodes (glob patterns); <name>_synced.srt or <name>.srt next to them")
    d.add_argument("--cache", type=Path, default=Path("output/stt_bench/sdh"))
    d.add_argument("--models", default="pyannote,resnet293")
    d.add_argument("--margins", default="0.05,0.1,0.2")
    d.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    d.add_argument("--turns", default="turns", choices=["turns", "exclusive"],
                   help="Diarization turns (may overlap) or exclusive turns (what words are labelled by)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    if args.cmd == "sdh":
        import glob

        media = sorted(Path(m) for pattern in args.media for m in (glob.glob(pattern) or [pattern]))
        totals = sdh_bench(media, args.cache, args.models.split(","), [float(m) for m in args.margins.split(",")],
                           args.device, args.turns, language="en")  # English SDH subtitles
        print(f"{'variant':26} {'lines':>6} {'on own speaker':>15} {'people':>7} {'merged':>7} {'moved':>6}")
        for variant, t in totals.items():
            print(f"{variant:26} {t['lines']:6d} {t['correct'] / t['lines']:14.1%} {t['people']:7d} {t['merged']:7d} "
                  f"{t['moved']:6d}")
        return 0
    rows = bench(args.data, args.hyp, args.models.split(","), [float(m) for m in args.margins.split(",")],
                 [None if m == "none" else float(m) for m in args.merges.split(",")], args.device)
    print(f"{'model':18} {'margin':>6} {'merge':>6} {'DER':>7} {'confus':>7} {'moved':>6} {'merged':>6}")
    for r in rows:
        print(f"{r['model']:18} {str(r['margin']):>6} {str(r['merge']):>6} {r['der']:7.4f} {r['confusion']:7.4f} "
              f"{r.get('moved', ''):>6} {r.get('merged', ''):>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
