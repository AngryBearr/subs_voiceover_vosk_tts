"""Wave 0J worker: ZONOS3-Mini generation and reverse-dubbing speech edits (runs in ``tmp_zonos3/repo/.venv``).

    <tmp_zonos3/repo/.venv/bin/python> -I research/w0j_zonos3_worker.py job.json results.json

Self-contained on purpose: it imports nothing from this repository, so no package of ``subs_env`` can leak into the
ZONOS3 environment (the harness runs it with ``-I`` and without ``PYTHONPATH``). The ``zonos3`` package is the
pinned checkout's (``<zonos3_repo>/model/src`` is put on ``sys.path`` when the venv does not install it).

The language model and its companions are loaded once per run, in the order of ``python -m zonos3.reference``:
``Zonos3LM.load`` -> ``ReferenceAssets.load(steer_bundle, accent_adapters)`` -> ``assets.grow(lm)`` (the speech-edit
LoRA's span-end token and marker rows) -> ``lm.append_text_rows(release.RELEASE_TEXT_ROWS)`` (the release LM's phoneme
/ start / pause rows). Weights go to ``HF_HUB_CACHE`` (``<zonos3 root>/hf_cache``), never to ``~/.cache``.

Job: ``{"zonos3_repo", "zonos3_root", "hf_cache", "device", "dtype", "model", "load_edit_lora", "items": [...]}``.

Item modes:

- ``generate``: one ``zonos3.reference.synth.synthesize`` request (``text``, ``language`` "ru", the reference clip
  ``ref_wav`` as ``speaker_audio_base64``, hidden-space ``controls`` such as ``{"emotions.angry": 2.0}``, ``seed``,
  ``stream`` false, optional steer-then-hold fields); writes 16-bit mono 44.1 kHz ``out_wav``.
- ``edit_patch``: the span ``[span_start_s, span_end_s]`` of ``source_wav`` regenerated with the speech-edit LoRA
  (``zonos3.reference.synth.edit_region``: the training edit layout of ``zonos3.tts.edit``, ended by the span-end
  token, the controls' hidden delta added on the generated fill frames only), spliced into the clip's ZAC codes
  (``zonos3.tts.edit.splice_edit``) and decoded whole (``full_edit_wav``, diagnostic); then only the edited stretch
  is transplanted into the ORIGINAL ``source_wav`` PCM at its own rate with 25 ms raised-cosine crossfades
  (``out_wav``): the untouched prefix and suffix are the original samples. Optional ``xfade_start_s`` /
  ``xfade_orig_end_s`` (Wave 0K) centre the two crossfades on those times (pauses inside the frame-rounded span)
  instead of on the codec frame edges; the right joint in the edit is shifted by the fill's length change.

Every item is wrapped in ``try``: a failure records ``error`` and ``trace`` and the batch goes on.
"""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini"
EDIT_LORA_URI = "hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora.pt"
EDIT_ADAPTER = "edit"  # file stem in the adapter directory = the accent adapter's name
BUNDLE_REL = "assets/steering/studio_bundle_mect60k_x10.json"
XFADE_S = 0.025  # raised-cosine crossfade at each joint of the transplant
MIN_SPAN_FRAMES = 3
MIN_FILL_RATIO = 0.7  # the server's EditRequest default: span-end masked until 70 % of the expected length
LEVEL_MATCH_MAX_DB = 6.0
STEER_FIELDS = ("steer_hold", "steer_onset_seconds", "steer_ramp_seconds")


# --- small self-contained helpers ------------------------------------------------------------------------------------
def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, data: Any) -> None:
    write_bytes_atomic(path, json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"))


def write_wav_atomic(path: Path, pcm: Any, rate: int, subtype: str = "PCM_16") -> None:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        sf.write(str(tmp), np.asarray(pcm, dtype=np.float32), int(rate), subtype=subtype, format="WAV")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_mono(path: Path) -> tuple[Any, int, str]:
    """Mono float32 samples, rate and the file's subtype (kept for a bit-exact rewrite)."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(path))
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.mean(axis=1), dtype=np.float32), int(rate), str(info.subtype)


def b64_file(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def max_vram_gb() -> float | None:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None


def reset_vram() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


# --- setup -----------------------------------------------------------------------------------------------------------
def setup_env(job: dict[str, Any]) -> None:
    """HF cache inside the ZONOS3 root (before huggingface_hub is imported) and the pinned ``zonos3`` package."""
    root = Path(job["zonos3_root"]).expanduser()
    os.environ["HF_HUB_CACHE"] = str(Path(job.get("hf_cache") or root / "hf_cache").expanduser())
    try:
        import zonos3  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(Path(job["zonos3_repo"]).expanduser() / "model" / "src"))
        import zonos3  # noqa: F401


def edit_adapter_dir(root: Path) -> Path:
    """``<root>/edit_adapter/edit.pt``: the release speech-edit LoRA, fetched into the HF cache once and copied."""
    from zonos3.utils import release

    folder = root / "edit_adapter"
    target = folder / f"{EDIT_ADAPTER}.pt"
    if not target.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        src = release.resolve_file(EDIT_LORA_URI)
        tmp = folder / f".{EDIT_ADAPTER}.pt.tmp"  # not *.pt: never listed as an adapter
        shutil.copyfile(src, tmp)
        os.replace(tmp, target)
    return folder


class Models:
    """The LM and its assets, loaded once (``zonos3.reference.__main__`` order)."""

    def __init__(self, job: dict[str, Any]) -> None:
        import torch

        from zonos3.models.text_extra import TextExtraRows
        from zonos3.reference.lm import Zonos3LM
        from zonos3.reference.synth import ReferenceAssets, ReferenceContext
        from zonos3.utils import release

        repo, root = Path(job["zonos3_repo"]).expanduser(), Path(job["zonos3_root"]).expanduser()
        self.device = torch.device(job.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if job.get("dtype", "bf16") == "bf16" else torch.float32
        self.model = str(job.get("model") or DEFAULT_MODEL)
        started = time.monotonic()
        self.lm = Zonos3LM.load(self.model, device=self.device, dtype=self.dtype)
        adapters = edit_adapter_dir(root) if job.get("load_edit_lora") else None
        self.assets = ReferenceAssets.load(steer_bundle=str(repo / BUNDLE_REL),
                                           accent_adapters=str(adapters) if adapters else None)
        self.assets.grow(self.lm)
        rows = job.get("phoneme_rows")
        if rows is None:
            rows = release.RELEASE_TEXT_ROWS if self.model == release.RELEASE_LM else None
        if rows:
            self.lm.append_text_rows(TextExtraRows.load(rows))
        c = self.lm.config
        ctx = ReferenceContext(self.lm, self.assets, self.device)
        bundle = self.assets.steer_bundle
        release_cfg = None if bundle is None or bundle.steer_release is None else {
            "onset_seconds": bundle.steer_release.onset_seconds, "ramp_seconds": bundle.steer_release.ramp_seconds,
            "hold": bundle.steer_release.hold, "exempt": list(bundle.steer_release.exempt)}
        self.frame_rate = float(ctx.frame_rate)
        self.info = {"model": self.model, "dtype": str(self.dtype), "device": str(self.device),
                     "load_s": round(time.monotonic() - started, 1), "edit_lora": bool(adapters),
                     "edit_adapter_dir": str(adapters) if adapters else None, "text_rows": rows,
                     "speaker_modes": list(ctx.speaker_modes), "frame_rate": self.frame_rate,
                     "n_codebooks": int(c.n_codebooks), "span_end_id": c.span_end_id,
                     "speaker_embedding_dim": int(getattr(c, "speaker_embedding_dim", 0) or 0),
                     "steering_sources": list(self.assets.steering_sources()), "steer_release": release_cfg,
                     "hf_hub_cache": os.environ.get("HF_HUB_CACHE"), "torch": torch.__version__}


# --- mode: generate --------------------------------------------------------------------------------------------------
def request_extras(item: dict[str, Any]) -> dict[str, Any]:
    from zonos3.tts.plan import GENERATE_DEFAULTS

    extra = {k: item[k] for k in (*STEER_FIELDS, "speaker_mode") if item.get(k) is not None}
    for key, value in (item.get("request_extra") or {}).items():
        if key not in GENERATE_DEFAULTS:
            raise ValueError(f"unknown GenerateRequest field {key!r}")
        extra[key] = value
    return extra


def run_generate(m: Models, item: dict[str, Any]) -> dict[str, Any]:
    from zonos3.generation import SAMPLE_RATE
    from zonos3.reference.synth import synthesize
    from zonos3.tts.audio import pcm16_wav_bytes

    controls = {str(k): float(v) for k, v in (item.get("controls") or {}).items() if float(v) != 0.0}
    request: dict[str, Any] = {"text": item["text"], "language": item.get("language", "ru"),
                               "speaker_audio_base64": b64_file(Path(item["ref_wav"])),
                               "controls": controls or None, "seed": int(item["seed"]), "stream": False,
                               **request_extras(item)}
    result = synthesize(m.lm, request, assets=m.assets, device=m.device, dtype=m.dtype)
    if not len(result.pcm):
        raise RuntimeError("ZONOS3 produced no audio")
    write_bytes_atomic(Path(item["out_wav"]), pcm16_wav_bytes(result.pcm, SAMPLE_RATE))
    return {"seconds": round(len(result.pcm) / SAMPLE_RATE, 3), "rate": SAMPLE_RATE, "eos_frame": result.eos_frame,
            "rows": len(result.rows), "seed": result.seed, "controls": controls,
            "hit_budget": result.eos_frame is None}


# --- mode: edit_patch ------------------------------------------------------------------------------------------------
def raised_cosine(n: int) -> Any:
    import numpy as np

    t = (np.arange(n, dtype=np.float64) + 0.5) / max(1, n)
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


def span_frames(start_s: float, end_s: float, total: int, frame_rate: float) -> tuple[int, int]:
    """``(start_frame, length_frames)`` covering the span on the codec grid, at least ``MIN_SPAN_FRAMES`` long and
    inside the clip."""
    start = max(0, int(math.floor(start_s * frame_rate)))
    end = min(total, int(math.ceil(end_s * frame_rate)))
    length = max(MIN_SPAN_FRAMES, end - start)
    if start + length > total:
        start = max(0, total - length)
    if start + length > total or length < 1:
        raise ValueError(f"span {start_s:.3f}-{end_s:.3f} s does not fit {total} frames")
    return start, length


def transplant(orig: Any, rate: int, edited: Any, start_s: float, orig_end_s: float, edit_end_s: float
               ) -> tuple[Any, dict[str, Any]]:
    """The original samples before ``start_s`` and after ``orig_end_s``, the edited samples between (``edited`` is
    the whole decoded edit at ``rate``, aligned with ``orig`` up to ``start_s``), joined by raised-cosine
    crossfades of ``XFADE_S`` centred on each joint."""
    import numpy as np

    n = max(2, int(round(XFADE_S * rate)))
    half = n // 2
    b0, b1 = int(round(start_s * rate)), int(round(orig_end_s * rate))
    e1 = int(round(edit_end_s * rate))
    a0 = max(0, b0 - half)  # first crossfade [a0, a0 + n)
    a1 = max(a0 + n, e1 - half)  # second crossfade in the edit [a1, a1 + n)
    c1 = max(0, b1 - half)  # ... against the original [c1, c1 + n)
    need = a1 + n
    if len(edited) < need:
        edited = np.concatenate([edited, np.zeros(need - len(edited), dtype=np.float32)])
    if c1 + n > len(orig):
        raise ValueError("the edited span reaches the end of the original clip: no room for the second crossfade")
    fade_in = raised_cosine(n)
    fade_out = 1.0 - fade_in
    head = orig[:a0]
    xf1 = orig[a0:a0 + n] * fade_out + edited[a0:a0 + n] * fade_in
    mid = edited[a0 + n:a1]
    xf2 = edited[a1:a1 + n] * fade_out + orig[c1:c1 + n] * fade_in
    tail = orig[c1 + n:]
    out = np.concatenate([head, xf1, mid, xf2, tail]).astype(np.float32)
    return out, {"xfade_samples": n, "head_samples": int(len(head)), "tail_samples": int(len(tail)),
                 "orig_tail_from": int(c1 + n), "edited_samples": int(a1 + n - a0)}


def level_match(orig44: Any, edited44: Any, start: int, orig_end: int, edit_end: int, guard: int) -> float:
    """Gain (linear) bringing the decoded edit's untouched context to the original's level (the codec round trip
    and the decoder change the level a little); clamped to +-``LEVEL_MATCH_MAX_DB``."""
    import numpy as np

    def ctx(x: Any, lo: int, hi_from: int) -> Any:
        return np.concatenate([x[:max(0, lo - guard)], x[hi_from + guard:]])

    a, b = ctx(orig44, start, orig_end), ctx(edited44, start, edit_end)
    if a.size < 100 or b.size < 100:
        return 1.0
    ra = float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))
    rb = float(np.sqrt(np.mean(np.square(b, dtype=np.float64))))
    if ra < 1e-6 or rb < 1e-6:
        return 1.0
    db = max(-LEVEL_MATCH_MAX_DB, min(LEVEL_MATCH_MAX_DB, 20 * math.log10(ra / rb)))
    return float(10 ** (db / 20))


def run_edit_patch(m: Models, item: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    import torchaudio.functional as AF
    from types import SimpleNamespace

    from zonos3.generation import EDIT_MAX_SECONDS, SAMPLE_RATE
    from zonos3.reference.accents import AccentState
    from zonos3.reference.synth import (EditLayout, _codec_decode, _speaker_embedding, edit_region, output_gain)
    from zonos3.tokenizer.dual_reference import encode_dual_reference
    from zonos3.tts.audio import output_pcm, pcm16_wav_bytes
    from zonos3.tts.edit import extract_fill, splice_edit
    from zonos3.tts.edit_runtime import fill_steering
    from zonos3.tts.plan import parse_request

    c = m.lm.config
    if c.span_end_id is None or EDIT_ADAPTER not in m.assets.accent_adapters:
        raise RuntimeError("edit_patch needs the speech-edit LoRA (job load_edit_lora true)")
    if m.device.type != "cuda":
        raise RuntimeError("encoding audio with the dual codec needs a CUDA device")
    source = Path(item["source_wav"])
    orig, rate, subtype = read_mono(source)
    wav = torch.from_numpy(orig)[None]
    index = m.device.index if m.device.index is not None else torch.cuda.current_device()
    codes = encode_dual_reference(wav, rate, max_seconds=EDIT_MAX_SECONDS, device=f"cuda:{index}")
    codes = codes.to(torch.int64)
    total = int(len(codes))
    fr = m.frame_rate
    start, length = span_frames(float(item["span_start_s"]), float(item["span_end_s"]), total, fr)
    spans = [[start, length]]
    transcript = str(item["transcript"]).replace("+", "").strip()
    language = item.get("language", "ru")
    embedding = None
    if int(getattr(c, "speaker_embedding_dim", 0) or 0) > 0:
        embedding = _speaker_embedding(m.lm, parse_request({"text": transcript,
                                                            "speaker_audio_base64": b64_file(source)}),
                                       m.assets, m.device)
    controls = {str(k): float(v) for k, v in (item.get("controls") or {}).items() if float(v) != 0.0}
    steer = {k: item.get(k) for k in STEER_FIELDS}
    job_view = SimpleNamespace(controls=controls or None, controls_text=transcript, speaker_embedding=embedding,
                               **steer)
    steering = fill_steering(m.assets.steer_bundle, job_view, hint="pass the steering bundle",
                             sources=m.assets.steering_sources(), hidden_size=int(c.dim), frame_rate=fr)
    n_cb = int(c.n_codebooks)
    min_frames = int(MIN_FILL_RATIO * length)
    budget = int(max(3 * length, length + 2 * fr)) + n_cb + 1
    request = {"text": transcript, "language": language, "seed": int(item["seed"]), "stream": False,
               "max_tokens": budget, "speaker_mode": "embedding",
               **{k: v for k, v in steer.items() if v is not None}}
    accents = AccentState.for_model(m.lm, m.assets.accent_adapters[EDIT_ADAPTER], 1.0)
    rows, eos_frame = edit_region(m.lm, request, assets=m.assets, layout=EditLayout(codes, spans, []),
                                  min_frames=min_frames, speaker_embedding=steering.speaker_embedding,
                                  hidden_delta=steering.hidden_delta, release_delta=steering.release_delta,
                                  accents=accents, device=m.device)
    # the finishing row only completes the delayed codebooks' flush (zonos3.reference.edit.generate_edit_fill)
    delayed = (torch.stack(rows[:-1])[:, :n_cb] if len(rows) > 1
               else torch.zeros((0, n_cb), dtype=torch.int32))
    fill, ended = extract_fill(delayed, eos_frame, audio_pad_id=c.audio_pad_id, codebook_sizes=c.codebook_sizes)
    if len(fill) < 1:
        raise RuntimeError(f"empty fill (eos_frame {eos_frame}, rows {len(rows)})")
    spliced = splice_edit(codes, spans, [fill])
    decode = _codec_decode(m.lm, m.assets, m.device, None)
    raw44 = np.asarray(decode(spliced.numpy()), dtype=np.float32).reshape(-1)
    gain = output_gain(c.audio_codec, None, None)
    write_bytes_atomic(Path(item["full_edit_wav"]), pcm16_wav_bytes(output_pcm(raw44, gain), SAMPLE_RATE))
    # the transplant: frame-aligned joints, the edited stretch level-matched to the original's context
    start_s, orig_end_s = start / fr, (start + length) / fr
    edit_end_s = (start + len(fill)) / fr
    orig44 = AF.resample(torch.from_numpy(orig)[None], rate, SAMPLE_RATE)[0].numpy() if rate != SAMPLE_RATE \
        else orig
    guard = int(0.05 * SAMPLE_RATE)
    match = level_match(orig44, raw44, int(start_s * SAMPLE_RATE), int(orig_end_s * SAMPLE_RATE),
                        int(edit_end_s * SAMPLE_RATE), guard)
    edited = raw44 * match
    if rate != SAMPLE_RATE:
        edited = AF.resample(torch.from_numpy(np.ascontiguousarray(edited))[None], SAMPLE_RATE, rate)[0].numpy()
    # optional joints inside detected pauses (Wave 0K): the codec span stays frame-rounded, only the crossfades move
    x_start, x_orig_end, x_edit_end = start_s, orig_end_s, edit_end_s
    if item.get("xfade_start_s") is not None and item.get("xfade_orig_end_s") is not None:
        half_s, clip_s = XFADE_S / 2, len(orig) / rate
        x_start = min(max(float(item["xfade_start_s"]), half_s), clip_s - XFADE_S)
        x_orig_end = min(max(float(item["xfade_orig_end_s"]), x_start + XFADE_S), clip_s - XFADE_S)
        x_edit_end = max(x_start + XFADE_S, x_orig_end + (len(fill) - length) / fr)
    out, joint = transplant(orig, rate, np.asarray(edited, dtype=np.float32), x_start, x_orig_end, x_edit_end)
    joint.update(xfade_start_s=round(x_start, 4), xfade_orig_end_s=round(x_orig_end, 4),
                 xfade_edit_end_s=round(x_edit_end, 4))
    keep = subtype if subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT") else "PCM_16"
    out_path = Path(item["out_wav"])
    write_wav_atomic(out_path, np.clip(out, -1.0, 1.0), rate, keep)
    back, _, _ = read_mono(out_path)
    head, tail_from = joint["head_samples"], joint["orig_tail_from"]
    tail_len = joint["tail_samples"]
    prefix_diff = float(np.max(np.abs(back[:head] - orig[:head]))) if head else 0.0
    suffix_diff = float(np.max(np.abs(back[len(back) - tail_len:] - orig[tail_from:]))) if tail_len else 0.0
    return {"rate": rate, "subtype": keep, "orig_frames": total, "start_frame": start, "length_frames": length,
            "fill_frames": int(len(fill)), "fill_ended_on_span_end": bool(ended), "eos_frame": eos_frame,
            "min_frames": min_frames, "max_tokens": budget, "span_start_s": round(start_s, 4),
            "orig_span_end_s": round(orig_end_s, 4), "edit_span_end_s": round(edit_end_s, 4),
            "requested_span": [float(item["span_start_s"]), float(item["span_end_s"])],
            "duration_delta_s": round((len(fill) - length) / fr, 4),
            "orig_seconds": round(len(orig) / rate, 4), "seconds": round(len(back) / rate, 4),
            "full_edit_seconds": round(len(raw44) / SAMPLE_RATE, 4), "level_match_db": round(20 * math.log10(match), 3),
            "controls": controls, "hidden_delta": steering.hidden_delta is not None,
            "release_delta": steering.release_delta is not None, "speaker_row": embedding is not None,
            "prefix_max_abs_diff": prefix_diff, "suffix_max_abs_diff": suffix_diff, **joint}


# --- main ------------------------------------------------------------------------------------------------------------
MODES = {"generate": run_generate, "edit_patch": run_edit_patch}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: w0j_zonos3_worker.py job.json results.json", file=sys.stderr)
        return 2
    job_path, results_path = Path(args[0]), Path(args[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    started = time.monotonic()
    setup_env(job)
    models = Models(job)
    print(f"[w0j] loaded {models.model} in {models.info['load_s']} s; modes {models.info['speaker_modes']}",
          file=sys.stderr, flush=True)
    out: list[dict[str, Any]] = []
    items = list(job.get("items") or [])
    for n, item in enumerate(items, 1):
        rec: dict[str, Any] = {"key": item["key"], "mode": item.get("mode")}
        t0 = time.monotonic()
        reset_vram()
        try:
            mode = MODES[str(item.get("mode"))]
            rec.update(mode(models, item))
            rec["error"] = None
        except Exception as exc:  # noqa: BLE001 - one item's failure is recorded, the batch goes on
            rec.update(error=f"{type(exc).__name__}: {exc}"[:500], trace=traceback.format_exc()[-4000:])
        rec.update(elapsed_s=round(time.monotonic() - t0, 2), max_vram_gb=max_vram_gb())
        out.append(rec)
        print(f"[w0j] {n}/{len(items)} {item['key']}: {rec.get('error') or 'ok'} ({rec['elapsed_s']} s)",
              file=sys.stderr, flush=True)
    write_json_atomic(results_path, {"info": models.info, "items": out,
                                     "total_s": round(time.monotonic() - started, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
