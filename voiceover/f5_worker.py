"""ESpeech F5-TTS synthesis job, run by ``voiceover.engine_f5`` inside ``f5_env``.

    f5_env/bin/python -m voiceover.f5_worker job.json results.json

The job lists lines: engine text (``+`` stress marks), a reference clip with its transcript, the
target length and the output WAV. Each line is synthesised at exactly that length (F5's own
length estimate counts UTF-8 bytes, so Cyrillic text would come out twice too long), heard by
GigaAM, and synthesised again with other seeds when a word is missing, garbled or drawn out
(with ``retry_lost_words`` also when a short word like "и" is not heard); the best take is kept.
``prefix`` ("— ") goes before the text and ``slack_s`` is added to the length: F5 swallows a
short first word less often then. A line with ``listen`` words (names, homographs: their stress
was checked) is also heard by TeraAnaly (``voiceover.stress_listen``) and taken again when the voice
said another stress; ``take_wav`` (a cached take not yet heard) is judged as the first take and
the new seeds follow its ``take_seed``. One model load for the whole job. Each finished line also
gets ``<key>.take.json`` next to its WAV, so an interrupted job is resumed by the engine, not redone.

Every result also has ``attempts_run`` (attempts executed; ``takes`` is the winner's number) and ``timing``
(seconds per phase, see ``voiceover.f5_stats``); the summary goes to the log and, with ``stats_path`` in the job,
to that JSON file. Reference loading is counted in ``sampling``.

Synthesis runs in the main thread (``DirectF5Synthesizer``): F5's ``infer_process`` starts a new thread for every
line, which sets up its CUDA state again each time (~0.15 s per line, 18% of the time at 32 steps). The direct path
does the same computation (loudness of the reference, its resampling, the text, ``fix_duration``, ``model.sample``,
Vocos) bit for bit, with the prepared reference kept for the whole job. A line F5 would split into several pieces
(long text for its reference) is made piece by piece in order, where F5 runs the pieces in parallel threads
that draw the random noise in any order (so such takes were not reproducible). ``compile`` in the job wraps the DiT in
``torch.compile`` (faster, slightly different audio, ~40 s to compile at the start).

Every take is also checked for acoustic defects (``voiceover.audio_quality``) after the engine's post-chain (edge trim
and pause reduction, ``trim`` in the job), as it will be cached. ``audio_check`` in the job: ``"retry"`` (default) makes
another take within ``attempts`` when a take passes the speech check but has an acoustic flag worth a retry (noise tail,
click, clipping, silence) and ranks the takes clean by text and sound > clean by text with an acoustic flag > with a
text flag, by score inside each group, so a take good by text is never given up for one that is not; ``"report"`` only
records the flags; ``"off"`` skips the check. The winner's flags are recorded as ``audio_flags``. The stress
listening (TeraAnaly) hears the same post-processed take (``processed_take``), not the raw one: in M3-B1 the raw take
let three borderline stresses pass that the cached audio did not have.

``rescue`` in the job (on by default via ``F5Engine`` / ``stt_config.json``; falsy if omitted in a raw worker job) adds a short ladder after the ordinary attempts when the best take still has a
text or acoustic flag (``rescue_steps``: final punctuation and no dash for short lines, +0.45 s of length, a stronger
guidance ``cfg_strength`` 2.5 with +0.30 s; another reference only with ``rescue_alt_ref`` and an ``alt_ref_wav`` /
``alt_ref_text`` on the item). The ladder stops at the first clean take; a winning rescue take is recorded as
``rescue_step``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from utils.atomic_io import fsync_file, write_text_atomic
from voiceover.f5_stats import LineTimer, format_summary, summarize

log = logging.getLogger("voiceover.f5_worker")

MODEL_CFG = {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512, "conv_layers": 4}
LOST_WORD_SCORE = 0.15  # per word of the text not heard (the speech check skips words under 3 letters)
AUDIO_CHECK_MODES = ("retry", "report", "off")
FINAL_PUNCTUATION = ".?!…"
SHORT_LINE_S = 1.3  # under this target length the rescue drops the dash before the text
RESCUE_CFG_STRENGTH = 2.5  # F5's default guidance is 2.0; 1.5 rescued 0 of 46 flagged lines in M3-B1 and is not used


@dataclass
class Take:
    """One take of a line and what was found in it; ``rank`` orders the takes (lower is better)."""

    rank: tuple[float, ...]
    wav: np.ndarray
    attempt: int
    check: dict[str, Any] | None
    stress: list[dict[str, Any]] = field(default_factory=list)
    audio_flags: list[str] | None = None
    rescue_step: str | None = None


def take_rank(score: float, text_bad: bool, audio_bad: bool, audio_check: str = "retry",
              audio_error: bool = False) -> tuple[float, ...]:
    """Sort key of a take, lower is better. With ``audio_check="retry"``: clean by text and verified sound (tier 0),
    then clean by text with an acoustic flag (tier 1), then clean by text whose acoustic check failed (tier 2, so an
    unchecked take never outranks a verified one), then with a text flag (acoustic flags do not matter there), by score
    inside each group; otherwise the score alone (the worker before the acoustic check)."""
    if audio_check != "retry":
        return (score,)
    audio_tier = 0.0 if text_bad else (2.0 if audio_error else (1.0 if audio_bad else 0.0))
    return (float(text_bad), audio_tier, score)


def processed_take(wav: np.ndarray, rate: int, trim: dict[str, Any]) -> np.ndarray:
    """A take after the engine's post-chain (edge trim, pause reduction), as it will be cached: (samples, channels)
    float32 so acoustic checks inspect every channel independently."""
    from voiceover.engine import postprocess_audio

    data = np.asarray(wav, dtype=np.float32)
    processed, _, _ = postprocess_audio(data if data.ndim == 2 else data[:, None], rate, trim)
    return np.asarray(processed, dtype=np.float32)


def take_audio_flags(wav: np.ndarray, rate: int, trim: dict[str, Any],
                     processed: np.ndarray | None = None) -> tuple[list[str], list[str]]:
    """``(flags, retry_flags)`` of a take after the engine's post-chain (as it will be cached); ``processed`` is that
    post-processed take when the caller already has it."""
    from voiceover.audio_quality import check_audio_quality

    result = check_audio_quality(processed_take(wav, rate, trim) if processed is None else processed, rate)
    return result.flags, result.retry_flags


CLOSING_DELIMITERS = "\"'»”’)]}›"


def rescue_steps(text: str, duration: float, prefix: str, slack: float, ref_wav: str, ref_text: str,
                 alt_ref_wav: str | None = None, alt_ref_text: str | None = None) -> list[dict[str, Any]]:
    """The rescue ladder for a line whose ordinary takes all have a flag, in order (only the steps that helped in
    M3-B1). Each step: ``name``, ``text``, ``prefix``, ``slack``, ``cfg_strength`` (None: F5's default), ``ref_wav``,
    ``ref_text``. ``text_soft`` (final full stop, no dash under ``SHORT_LINE_S``) is skipped when it would change
    nothing; ``alt_ref`` is there only when both alternative reference fields are given."""
    base = {"text": text, "prefix": prefix, "slack": slack, "cfg_strength": None, "ref_wav": ref_wav,
            "ref_text": ref_text}
    steps: list[dict[str, Any]] = []
    ends = text.rstrip().rstrip(CLOSING_DELIMITERS).rstrip().endswith(tuple(FINAL_PUNCTUATION))
    short = duration < SHORT_LINE_S
    if not ends or (short and prefix):
        steps.append({**base, "name": "text_soft", "text": text if ends else text.rstrip() + ".",
                      "prefix": "" if short else prefix})
    steps.append({**base, "name": "dur_plus", "slack": slack + 0.45})
    steps.append({**base, "name": "cfg_high_dur", "cfg_strength": RESCUE_CFG_STRENGTH, "slack": slack + 0.30})
    if alt_ref_wav and alt_ref_text:
        steps.append({**base, "name": "alt_ref", "ref_wav": alt_ref_wav, "ref_text": alt_ref_text})
    return steps


@dataclass
class PreparedRef:
    """A reference clip as F5's ``infer_batch_process`` prepares it (mono, loudness raised, 24 kHz, on the device)."""

    audio: Any  # torch tensor (1, samples) at the model's rate, on the device
    rms: Any  # loudness of the original clip (0-d torch tensor, as F5 keeps it)
    ref_text: str  # transcript, with a space added after a final one-byte character (F5's rule)
    max_chars: int  # F5's piece length for this reference (``infer_process``)


class DirectF5Synthesizer:
    """F5 ``infer_process`` without its thread per line: same audio, references prepared once per job.

    ``utils`` is ``f5_tts.infer.utils_infer`` (passed in so tests can fake it)."""

    def __init__(self, model: Any, vocoder: Any, utils: Any, torch_module: Any, torchaudio_module: Any) -> None:
        self.model, self.vocoder, self.utils = model, vocoder, utils
        self.torch, self.torchaudio = torch_module, torchaudio_module
        self.refs: dict[tuple[str, str], PreparedRef] = {}
        self.direct_lines = 0
        self.split_lines = 0  # lines F5 splits into several pieces

    def prepare(self, ref_wav: str, ref_text: str) -> PreparedRef:
        key = (ref_wav, ref_text)
        if key in self.refs:
            return self.refs[key]
        torch, u = self.torch, self.utils
        audio, sr = self.torchaudio.load(ref_wav)
        max_chars = int(len(ref_text.encode("utf-8")) / (audio.shape[-1] / sr) * (22 - audio.shape[-1] / sr))
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        rms = torch.sqrt(torch.mean(torch.square(audio)))
        if rms < u.target_rms:
            audio = audio * u.target_rms / rms
        if sr != u.target_sample_rate:
            audio = self.torchaudio.transforms.Resample(sr, u.target_sample_rate)(audio)
        text = ref_text + " " if len(ref_text[-1].encode("utf-8")) == 1 else ref_text
        self.refs[key] = PreparedRef(audio.to(u.device), rms, text, max_chars)
        return self.refs[key]

    def synthesize(self, ref_wav: str, ref_text: str, gen_text: str, nfe_step: int,
                   fix_duration: float, cfg_strength: float | None = None) -> tuple[Any, int]:
        """One take: ``(wave, sample_rate)``. A long text is split into pieces like F5 does, each gets its share of
        ``fix_duration`` and the pieces are cross-faded; F5 runs the pieces in parallel threads (which take the
        random numbers in any order), here they run one after another. ``cfg_strength`` None is F5's default."""
        u = self.utils
        ref = self.prepare(ref_wav, ref_text)
        pieces = u.chunk_text(gen_text, max_chars=ref.max_chars)
        if not pieces:
            raise ValueError(f"F5 got no text to synthesise: {gen_text!r}")
        if len(pieces) == 1:
            self.direct_lines += 1
            return self._piece(ref, pieces[0], nfe_step, fix_duration, cfg_strength), u.target_sample_rate
        self.split_lines += 1
        ref_sec = (ref.audio.shape[-1] // u.hop_length) * u.hop_length / u.target_sample_rate
        weights = [len(piece.encode("utf-8")) for piece in pieces]
        allocatable = fix_duration - ref_sec + u.cross_fade_duration * (len(pieces) - 1)
        waves = [self._piece(ref, piece, nfe_step, ref_sec + allocatable * w / sum(weights), cfg_strength)
                 for piece, w in zip(pieces, weights)]
        return cross_fade(waves, int(u.cross_fade_duration * u.target_sample_rate)), u.target_sample_rate

    def _piece(self, ref: PreparedRef, text: str, nfe_step: int, fix_duration: float,
               cfg_strength: float | None = None) -> Any:
        """F5's ``infer_batch_process._infer_basic`` with a fixed duration."""
        torch, u = self.torch, self.utils
        ref_audio_len = ref.audio.shape[-1] // u.hop_length
        duration = int(fix_duration * u.target_sample_rate / u.hop_length)
        with torch.inference_mode():
            generated, _ = self.model.sample(cond=ref.audio, text=u.convert_char_to_pinyin([ref.ref_text + text]),
                                             duration=duration, steps=nfe_step,
                                             cfg_strength=u.cfg_strength if cfg_strength is None else cfg_strength,
                                             sway_sampling_coef=u.sway_sampling_coef)
            generated = generated.to(torch.float32)[:, ref_audio_len:, :].permute(0, 2, 1)
            wave = self.vocoder.decode(generated)
            if ref.rms < u.target_rms:
                wave = wave * ref.rms / u.target_rms
            return wave.squeeze().cpu().numpy()


def cross_fade(waves: list[np.ndarray], samples: int) -> np.ndarray:
    """F5's linear cross-fade of consecutive pieces (``infer_batch_process``)."""
    final = waves[0]
    for wave in waves[1:]:
        n = min(samples, len(final), len(wave))
        if n <= 0:
            final = np.concatenate([final, wave])
            continue
        overlap = final[-n:] * np.linspace(1, 0, n) + wave[:n] * np.linspace(0, 1, n)
        final = np.concatenate([final[:-n], overlap, wave[n:]])
    return final


def compile_transformer(model: Any, torch_module: Any, compile_fn: Callable[..., Any] | None = None) -> None:
    """Wrap the DiT in ``torch.compile`` (dynamic shapes: every line has another length); compiled on first use."""
    torch_module._dynamo.config.cache_size_limit = max(64, torch_module._dynamo.config.cache_size_limit)
    model.transformer = (compile_fn or torch_module.compile)(model.transformer, dynamic=True)


def run(job: dict[str, Any]) -> list[dict[str, Any]]:
    import torch
    import torchaudio
    from f5_tts.infer import utils_infer
    from f5_tts.infer.utils_infer import load_model, load_vocoder
    from f5_tts.model import DiT
    from huggingface_hub import hf_hub_download

    from voiceover.speech_check import (RETRY_FLAGS, Recognizer, check_audio, check_clip, clip_score, leading_extra,
                                        missing_words, plain_words)
    from voiceover.stress_listen import STRESS_SCORE, StressListener, hear, record, wrong_words

    repo = job.get("model", "ESpeech/ESpeech-TTS-1_RL-V2")
    model = load_model(DiT, MODEL_CFG, hf_hub_download(repo, job.get("checkpoint", "espeech_tts_rlv2.pt")),
                       vocab_file=hf_hub_download(repo, "vocab.txt"))
    vocoder = load_vocoder()
    if job.get("compile"):
        compile_transformer(model, torch)
    synth = DirectF5Synthesizer(model, vocoder, utils_infer, torch, torchaudio)
    recognizer = Recognizer(job.get("device", "cuda")) if job.get("attempts", 3) > 1 else None
    prefix, slack = str(job.get("prefix", "")), float(job.get("slack_s", 0.0))
    retry_lost = bool(job.get("retry_lost_words", False))
    audio_check, trim = str(job.get("audio_check", "retry")), dict(job.get("trim") or {})
    if audio_check not in AUDIO_CHECK_MODES:
        raise ValueError(f"audio_check must be one of {AUDIO_CHECK_MODES}, got {audio_check!r}")
    listener = StressListener(job.get("device", "cuda")) if recognizer and any(i.get("listen") for i in job["items"]) \
        else None
    ref_seconds: dict[str, float] = {}
    results: list[dict[str, Any]] = []
    t0 = time.time()
    for n, item in enumerate(job["items"], 1):
        timer = LineTimer()
        ref = item["ref_wav"]
        if ref not in ref_seconds:
            ref_seconds[ref] = sf.info(ref).duration
        best: Take | None = None
        listen = set(item.get("listen") or []) if listener else set()
        first_seed = int(item.get("take_seed", 1234))
        attempts = int(job.get("attempts", 3))

        def judge(wav: np.ndarray, rate: int, attempt: int, step: str | None = None) -> bool:
            """Check one take, keep it when it is the best so far; True when it needs no further take."""
            nonlocal best
            wav = np.asarray(wav, dtype=np.float32)
            check = None
            if recognizer:
                with timer.phase("check"):
                    heard, words = recognizer(wav, rate)
                    check = check_clip({"tts_text": item["text"]}, heard, words, len(wav) / rate)
                    cut = leading_extra(item["text"], words)
                    if cut and cut > 0.15:  # the end of the reference spoken before the line: cut it off,
                        # unless that checks worse (the ASR split the first word: "Кортни" -> "корт ни")
                        cut_wav = wav[int((cut - 0.05) * rate):]
                        cut_check = check_audio(recognizer, item["text"], cut_wav, rate)
                        timer.cut_rechecks += 1
                        if clip_score(cut_check) <= clip_score(check):
                            wav, check = cut_wav, cut_check
            lost = missing_words(plain_words(item["text"]), plain_words(check["heard"])) if check else 0
            score = (clip_score(check) + (LOST_WORD_SCORE * lost if retry_lost else 0.0)) if check else 0.0
            processed: np.ndarray | None = None
            process_error = False
            if listen or audio_check != "off":  # the take as it will be cached, for the stress and the sound
                with timer.phase("check"):
                    try:
                        processed = processed_take(wav, rate, trim)
                    except Exception as exc:  # noqa: BLE001 - the post-chain check must never cost the line
                        log.warning("post-processing for the checks failed for %s: %s", item["key"], exc)
                        process_error = True
            src_wav = processed if processed is not None and processed.size else wav
            heard_wav = src_wav.mean(axis=1) if src_wav.ndim == 2 else src_wav
            stress: list[dict[str, Any]] = []
            if listen:
                timer.stress_listened = True
                with timer.phase("stress"):
                    stress = hear(listener, heard_wav, rate, item["text"], listen)  # type: ignore[arg-type]
                score += STRESS_SCORE * wrong_words(stress)
            audio_flags: list[str] | None = None
            audio_bad = False
            audio_error = False
            if audio_check != "off":
                with timer.phase("check"):
                    try:
                        if process_error:
                            raise RuntimeError("post-processing failed")
                        audio_flags, retry_audio = take_audio_flags(wav, rate, trim, processed=processed)
                    except Exception as exc:  # noqa: BLE001 - the acoustic check must never cost the line
                        log.warning("acoustic check failed for %s: %s", item["key"], exc)
                        retry_audio = []
                        audio_error = True
                audio_bad = bool(retry_audio)
            text_bad = bool(check and (set(RETRY_FLAGS) & set(check["flags"]) or (retry_lost and lost)
                                       or wrong_words(stress)))
            rank = take_rank(score, text_bad, audio_bad, audio_check, audio_error=audio_error)
            if best is None or rank < best.rank:
                best = Take(rank, wav, attempt, check, stress, audio_flags, step)
            return not check or not (text_bad or (audio_check == "retry" and (audio_bad or audio_error)))

        try:
            passed = False
            for attempt in range(attempts):
                if attempt == 0 and item.get("take_wav"):  # the cached take, heard before any new one
                    with timer.phase("take_read"):
                        wav, rate = sf.read(item["take_wav"], dtype="float32")
                else:
                    torch.manual_seed(first_seed + attempt)
                    nfe, fix = int(job.get("nfe", 32)), ref_seconds[ref] + float(item["duration"]) + slack
                    timer.attempts += 1
                    with timer.phase("sampling"):
                        wav, rate = synth.synthesize(ref, item["ref_text"], prefix + item["text"], nfe, fix)
                passed = judge(wav, rate, attempt)
                if passed:
                    break
            if job.get("rescue") and attempts > 1 and not passed:
                alt = (item.get("alt_ref_wav"), item.get("alt_ref_text")) if job.get("rescue_alt_ref") else (None, None)
                steps = rescue_steps(item["text"], float(item["duration"]), prefix, slack, ref, item["ref_text"], *alt)
                for n_step, step in enumerate(steps):
                    if step["ref_wav"] not in ref_seconds:
                        ref_seconds[step["ref_wav"]] = sf.info(step["ref_wav"]).duration
                    attempt = attempts + n_step
                    torch.manual_seed(first_seed + attempt)
                    nfe = int(job.get("nfe", 32))
                    fix = ref_seconds[step["ref_wav"]] + float(item["duration"]) + float(step["slack"])
                    extra = {} if step["cfg_strength"] is None else {"cfg_strength": float(step["cfg_strength"])}
                    timer.attempts += 1
                    with timer.phase("sampling"):
                        wav, rate = synth.synthesize(step["ref_wav"], step["ref_text"], step["prefix"] + step["text"],
                                                     nfe, fix, **extra)
                    if judge(wav, rate, attempt, step["name"]):
                        break
            assert best is not None
            wav_tmp = Path(item["out_wav"]).with_name(f".{Path(item['out_wav']).name}.tmp")
            with timer.phase("write"):
                sf.write(str(wav_tmp), best.wav, rate, subtype="PCM_16", format="WAV")  # whole or not at all
                fsync_file(wav_tmp)
                os.replace(wav_tmp, item["out_wav"])
            entry: dict[str, Any] = {"key": item["key"], "seed": first_seed + best.attempt, "takes": best.attempt + 1,
                                     "error": None}
            if best.check:
                entry["check"] = {k: best.check[k] for k in ("cer", "stretch", "flags", "heard")}
            if listen:
                entry["stress"] = record(item["listen"], best.stress)
            if best.audio_flags is not None:
                entry["audio_flags"] = best.audio_flags
            if best.rescue_step:
                entry["rescue_step"] = best.rescue_step
            entry.update(attempts_run=timer.attempts, timing=timer.record())
            # written after the WAV: an interrupted job leaves its finished lines for the next run
            write_text_atomic(Path(item["out_wav"]).with_suffix(".take.json"), json.dumps(entry, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001 - recorded per line, never hidden
            entry = {"key": item["key"], "error": f"{type(exc).__name__}: {exc}"[:500], "attempts_run": timer.attempts,
                     "timing": timer.record()}
        results.append(entry)
        if n % 50 == 0:
            log.info("f5: %d/%d lines, %.1f s per line", n, len(job["items"]), (time.time() - t0) / n)
    if synth.split_lines:
        log.info("f5: %d takes made in several pieces (long text for the reference)", synth.split_lines)
    timed = [r for r in results if "timing" in r]
    if timed:
        summary = summarize([r["timing"] for r in timed])
        if torch.cuda.is_available():  # the largest video memory this worker held (PyTorch's allocator), for stt.gpu_budget
            summary["peak_vram_mb"] = {"allocated": round(torch.cuda.max_memory_allocated() / 2**20),
                                       "reserved": round(torch.cuda.max_memory_reserved() / 2**20)}
            log.info("f5 peak video memory: %s MB", summary["peak_vram_mb"])
        log.info(format_summary(summary))
        if job.get("stats_path"):
            write_text_atomic(job["stats_path"], json.dumps({"summary": summary, "lines": [
                {"key": r["key"], "error": r.get("error"), "takes": r.get("takes"), **r["timing"]} for r in timed]},
                ensure_ascii=False, indent=1))
    return results


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    results = run(job)
    write_text_atomic(args[1], json.dumps(results, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
