"""Episode transcription: diarization + ASR + voice profiles -> speaker-attributed subtitles.

Run from the repo root (each model stage runs in its own venv, results are cached):
    subs_env/bin/python -m stt.transcribe EPISODE.mkv --out output/stt/ep01 \
        --asr whisper-large-v3 --diarizer pyannote-community-1

Outputs in --out:
    audio.wav, chunks.json        decoded 16 kHz mono audio and VAD chunks
    diarization.<diarizer>.json   speaker turns (+ exclusive turns, speaker embeddings)
    diarization.<diarizer>.refined.<model>.json   turns re-assigned by a stronger voice model
                                  (--refine-speakers, stt.refine_speakers); used for the subtitles
    asr.<model>.json              ASR segments with word timings
    voice.<diarizer>.json         gender/age per diarized speaker
    words.json                    every word with time and speaker
    asr.fill.json, fill.json      with --fill: second recognition of stretches without words (stt.fill)
    onscreen.json                 with OCR: on-screen captions, name cards, lower thirds to show in Russian (stt.onscreen)
    subs.en.json / subs.en.srt    cues in the project subtitle schema (+ speaker, overlap)
    subs.en.speakers.srt          the same cues prefixed with speaker IDs, for review
    speakers.json                 speaker cards: ID, talk time, gender, age, embedding
    subtitle_hints.json           with --subtitles: what existing subtitles told about who speaks (stt.subtitle_hints)
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stt import gpu_budget, progress
from stt.refine_speakers import EMBEDDER_NAMES, model_cache_key, valid_embedder_name
from stt.runner import load_json, save_json

if TYPE_CHECKING:
    from stt.assemble import Cue, CueOptions
    from stt.diarize import Diarization
    from stt.types import Word

log = logging.getLogger("stt.transcribe")


def _srt_time(ms: int) -> str:
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def write_srt(path: Path, records: list[dict[str, Any]], *, with_speaker: bool) -> None:
    blocks = []
    for r in records:
        text = " ".join(r["text"])
        if with_speaker:
            text = f"[{r['speaker'] or '??'}{'*' if r.get('overlap') else ''}] {text}"
        blocks.append(f"{r['index']}\n{_srt_time(r['start'])} --> {_srt_time(r['end'])}\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def assemble_cues(words: list[Word], diarization: Diarization, options: CueOptions, *, offset: float,
                  gender_of: Callable[[str], str], extra_labels: Iterable[str] = ()
                  ) -> tuple[list[Cue], dict[str, str], list[dict[str, Any]]]:
    """Cues, speaker ids (S01.. by first appearance, then ``extra_labels``) and subtitle records of labelled words.

    Shared by the transcription and by ``stt.season_voices``, which assigns the speakers again."""
    from stt.assemble import build_cues, mark_overlaps, speaker_ids, subtitle_records

    cues = build_cues(words, options)
    mark_overlaps(cues, diarization)
    ids = speaker_ids(cues)
    for label in extra_labels:
        ids.setdefault(label, f"S{len(ids) + 1:02d}")
    genders = {ids[label]: gender_of(label) for label in ids}
    return cues, ids, subtitle_records(cues, ids, genders, offset_s=offset)


def write_transcript(out: Path, records: list[dict[str, Any]], words: list[Word], ids: dict[str, str],
                     offset: float) -> None:
    """``subs.en.json``, ``subs.en.srt``, ``subs.en.speakers.srt`` and ``words.json`` (times shifted by ``offset``)."""
    save_json(out / "subs.en.json", records)
    write_srt(out / "subs.en.srt", records, with_speaker=False)
    write_srt(out / "subs.en.speakers.srt", records, with_speaker=True)
    save_json(
        out / "words.json",
        [{**{k: v for k, v in asdict(w).items() if k != "caption" or v},  # caption only when set
          "start": round(w.start + offset, 3), "end": round(w.end + offset, 3),
          "speaker": ids.get(w.speaker) if w.speaker else None} for w in words],
    )


def _tagger_for_records(records: list[dict[str, Any]], offset: float,
                        tagged_spans: list[tuple[float, float, dict[str, float]]] | None) -> dict[int, dict[str, float]] | None:
    """Map segment-level AudioTagger scores onto assembled cue indices by largest temporal overlap."""
    if not tagged_spans:
        return None
    by_index: dict[int, dict[str, float]] = {}
    for rec in records:
        idx = rec.get("index")
        if idx is None:
            continue
        c_start = float(rec["start"]) / 1000.0 - offset
        c_end = float(rec["end"]) / 1000.0 - offset
        best_ov = 0.0
        best_scores: dict[str, float] | None = None
        for s_start, s_end, scores in tagged_spans:
            ov = min(c_end, s_end) - max(c_start, s_start)
            if ov > best_ov:
                best_ov = ov
                best_scores = scores
        if best_scores is not None:
            by_index[int(idx)] = best_scores
    return by_index or None


def write_acoustic(out: Path, records: list[dict[str, Any]], offset: float, audio: Any = None,
                   tagger_by_index: dict[int, dict[str, float]] | None = None) -> bool:
    """``acoustic.json``: the acoustic profile of every cue of ``records`` (fast CPU measurements, ``stt.acoustic``).

    ``records`` are the cues of ``subs.en.json`` (media time, ms); ``audio.wav`` of ``out`` starts at ``offset``
    seconds. ``audio`` is that file when the caller has it in memory. Removes any stale ``acoustic.json`` if the
    file cannot be written so downstream consumers never read outdated cue indices.
    """
    acoustic_path = out / "acoustic.json"
    audio_path = out / "audio.wav"
    if not records or not audio_path.is_file():
        acoustic_path.unlink(missing_ok=True)
        return False
    try:
        from stt import acoustic
        from stt.audio import SAMPLE_RATE, read_wav

        if audio is None:
            audio = read_wav(audio_path)
        data = acoustic.analyze_cues(audio, SAMPLE_RATE, records, offset_s=offset,
                                     tagger_by_index=tagger_by_index)
        acoustic.save_acoustic(acoustic_path, data)
    except Exception as exc:  # noqa: BLE001 - optional metadata stage must never break transcribe or season_voices
        acoustic_path.unlink(missing_ok=True)
        log.warning("acoustic.json not written: %s", exc)
        return False
    return True


def tag_music_candidates(args: argparse.Namespace, out: Path, logs: Path, audio: str, segments: list[Any],
                         diarization: Diarization, force: bool) -> dict[int, dict[str, float]] | None:
    """Audio-tagger scores for the segments that may be singing, by position in ``segments`` (None: no scores).

    Validates cached ``acoustic_tag.json`` against ``model``, ``spans_sha1`` and ``available: true`` (so a model
    change, a failed/offline earlier run, or a corrupted JSON always triggers a clean retry without stale scores)."""
    import hashlib
    import json as _json

    from stt.speech_filter import music_candidate_indices

    spans_path, tag_path = out / "acoustic_tag.spans.json", out / "acoustic_tag.json"
    cand_idxs = music_candidate_indices(segments, diarization)
    if not cand_idxs:
        tag_path.unlink(missing_ok=True)
        spans_path.unlink(missing_ok=True)
        return None
    spans = [{"id": i, "start": segments[i].start, "end": segments[i].end} for i in cand_idxs]
    raw_spans = (_json.dumps(spans, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    spans_sha1 = hashlib.sha1(raw_spans).hexdigest()[:12]
    if not force and tag_path.is_file():
        try:
            cached = load_json(tag_path)
            if (isinstance(cached, dict) and cached.get("available") is True
                    and cached.get("model") == args.tagger_model
                    and cached.get("spans_sha1") == spans_sha1
                    and isinstance(cached.get("scores"), dict)):
                return {int(k): v for k, v in cached["scores"].items()}
        except (OSError, ValueError, TypeError):
            pass
    # Remove any previous tag output BEFORE writing updated spans so a worker crash never leaves mismatched cache
    tag_path.unlink(missing_ok=True)
    spans_path.parent.mkdir(parents=True, exist_ok=True)
    spans_path.write_bytes(raw_spans)
    tag_args = ["acoustic-tag", "--audio", audio, "--spans", str(spans_path), "--out", str(tag_path),
                "--model", args.tagger_model, "--device", args.device]
    try:
        tag_data = run_stage("acoustic_tag", "subs_env", tag_args, tag_path, logs, True)
    except RuntimeError as exc:  # the tagger is a refinement: without it the heuristics decide alone
        tag_path.unlink(missing_ok=True)
        log.warning("Audio tagger failed, music filtering keeps its heuristics: %s", exc)
        return None
    if not isinstance(tag_data, dict) or not tag_data.get("available", False):
        log.warning("Audio tagger %s is not available, music filtering keeps its heuristics", args.tagger_model)
        return None
    return {int(k): v for k, v in (tag_data.get("scores") or {}).items()}


def prepare_audio(media: Path, out: Path, start: float, duration: float | None, force: bool,
                  language: str | None = None) -> tuple[float, bool]:
    """Decode the media interval to audio.wav and compute VAD chunks.

    ``language`` (the ASR language, ``show.source_lang``) picks the audio stream of a video with several
    (``stt.audio.select_audio_stream``); a stream other than the first is recorded in ``source.json`` as
    ``audio_stream`` (the clips of ``stt.voice_bank`` read the same one), so an ``audio.wav`` decoded from another
    stream is decoded again while single-stream videos keep their cache.

    Returns (audio duration, whether audio was (re)decoded, invalidating later stages).
    """
    from stt.audio import SAMPLE_RATE, audio_stream_index, load_audio, read_wav, save_wav
    from stt.vad import asr_chunks, vad_settings

    stream = audio_stream_index(media, language)
    source: dict[str, Any] = {"media": str(media.resolve()), "start": start, "duration": duration,
                              "size": media.stat().st_size, "vad": vad_settings()}
    if stream:
        source["audio_stream"] = stream
    source_path, audio_path, chunks_path = out / "source.json", out / "audio.wav", out / "chunks.json"
    if not force and source_path.exists() and audio_path.exists() and chunks_path.exists():
        if load_json(source_path) == source:
            return len(read_wav(audio_path)) / SAMPLE_RATE, False
    log.info("Decoding audio from %s", media.name)
    save_wav(audio_path, load_audio(media, start=start, duration=duration, stream=stream))
    audio = read_wav(audio_path)
    save_json(chunks_path, [[round(s, 3), round(e, 3)] for s, e in asr_chunks(audio)])
    save_json(source_path, source)
    return len(audio) / SAMPLE_RATE, True


def cast_genders(path: Path) -> dict[str, str]:
    """Lower-case full and first names of the cast -> gender (a first name two members share is left out)."""
    try:
        cast = load_json(path) if path.exists() else {}
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    firsts: dict[str, set[str]] = {}
    for person in cast.get("cast") or [] if isinstance(cast, dict) else []:
        name, gender = str(person.get("name") or "").strip(), person.get("gender")
        if not name or gender not in ("male", "female"):
            continue
        out[name.lower()] = gender
        firsts.setdefault(name.split()[0].lower(), set()).add(gender)
    out.update({first: next(iter(g)) for first, g in firsts.items() if len(g) == 1 and first not in out})
    return out


def run_stage(name: str, env: str, args: list[str], out_path: Path, log_dir: Path, force: bool,
              *, count_step: bool = True) -> dict[str, Any]:
    """Run a cached worker stage; returns its JSON (`count_step=False`: the caller reports the progress step)."""
    from stt.worker import call

    if out_path.exists() and not force:
        log.info("[%s] cached: %s", name, out_path.name)
        data = load_json(out_path)
    else:
        log.info("[%s] running in %s ...", name, env)
        t0 = time.perf_counter()
        data = call(env, args, out_path, log_dir / f"{name}.log")
        log.info("[%s] done in %.1fs", name, time.perf_counter() - t0)
    if count_step:
        _step_done()
    return data


def _step_done() -> None:
    """One more worker step finished (or found cached) in the progress of the stage; steps nobody planned grow the total."""
    tracker = progress.current()
    if tracker is not None:
        done = (tracker.done or 0) + 1
        progress.tick(done, max(done, tracker.total or 0), "steps")


class BackgroundStage:
    """A cached worker stage in a background thread; `join` returns its JSON or re-raises its failure.

    The worker is a subprocess with its own log file (`logs/<name>.log`), so a stage running next to the
    others never shares a log with them. Progress steps are counted by `join` in the calling thread.
    """

    def __init__(self, name: str, env: str, args: list[str], out_path: Path, log_dir: Path, force: bool) -> None:
        self.name = name
        self.cached = out_path.exists() and not force
        self.run_s = 0.0  # wall time of the run in the thread (0 when cached)
        self.wait_s = 0.0  # how long `join` blocked the caller
        self._data: dict[str, Any] | None = None
        self._error: BaseException | None = None

        def target() -> None:
            t0 = time.perf_counter()
            try:
                self._data = run_stage(name, env, args, out_path, log_dir, force, count_step=False)
            except BaseException as exc:  # re-raised in join(), as if the stage had run inline
                self._error = exc
            self.run_s = 0.0 if self.cached else time.perf_counter() - t0

        self._thread = threading.Thread(target=target, name=f"stage-{name}", daemon=True)
        self._thread.start()

    def wait(self) -> None:
        """Block until the thread ends, without looking at the result."""
        t0 = time.perf_counter()
        self._thread.join()
        self.wait_s += time.perf_counter() - t0

    def join(self) -> dict[str, Any]:
        self.wait()
        if self._error is not None:
            raise self._error
        assert self._data is not None
        _step_done()
        return self._data

    @property
    def hidden_s(self) -> float:
        """Seconds of the stage that ran behind other work (not waited for)."""
        return max(0.0, self.run_s - self.wait_s)


def transcribe(args: argparse.Namespace) -> Path:
    from stt.asr import ASR_MODELS
    from stt.diarize import DIARIZERS

    wall0 = time.perf_counter()
    media, out = Path(args.media), Path(args.out)
    if not media.is_file():
        raise SystemExit(f"Media not found: {media}")
    if args.asr not in ASR_MODELS:
        raise SystemExit(f"Unknown ASR model {args.asr!r}; known: {list(ASR_MODELS)}")
    if args.diarizer not in DIARIZERS:
        raise SystemExit(f"Unknown diarizer {args.diarizer!r}; known: {list(DIARIZERS)}")
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    # worker steps: speakers, [refinement], recognition (+ models fused), [on-screen text], voices
    progress.tick(0, 2 + (args.refine_speakers != "none") + 1 + len([m for m in (args.fuse or "").split(",") if m.strip()])
                  + bool(args.ocr), "steps")
    stages = set(args.force or [])
    all_forced = "all" in stages or args.force == []  # bare --force recomputes everything

    duration, decoded = prepare_audio(media, out, args.start, args.duration, all_forced or "audio" in stages,
                                     getattr(args, "language", None))
    all_forced = all_forced or decoded
    log.info("Audio: %.1f min", duration / 60)
    audio, chunks = str(out / "audio.wav"), str(out / "chunks.json")

    # On-screen text needs only the video: scan it in the background while the GPU models run in turn, if the card
    # has room for it beside them (gpu.parallel); otherwise it runs after the alignment, as before.
    ocr_job: BackgroundStage | None = None
    ocr_inline: Callable[[], dict[str, Any]] | None = None
    ocr_overlapped = False
    if args.ocr:
        ocr_path = out / "ocr.json"
        ocr_args = ["ocr", "--media", str(media.resolve()), "--out", str(ocr_path), "--device", args.device,
                    "--start", str(args.start), "--fps", str(args.ocr_fps)]
        ocr_args += ["--duration", str(args.duration)] if args.duration else []
        ocr_forced = all_forced or "ocr" in stages
        # a cached scan costs nothing: it is simply read; the card is asked only when the scan has to run
        ocr_overlapped = (ocr_path.exists() and not ocr_forced) or gpu_budget.allow_overlap(
            "ocr", getattr(args, "gpu_parallel", "auto"), uses_gpu=args.device != "cpu")
        if ocr_overlapped:
            ocr_job = BackgroundStage("ocr", "subs_env", ocr_args, ocr_path, logs, ocr_forced)
        else:
            ocr_inline = lambda: run_stage("ocr", "subs_env", ocr_args, ocr_path, logs, ocr_forced)  # noqa: E731
    try:
        return _transcribe_steps(args, media, out, logs, duration, audio, chunks, stages, all_forced,
                                 ocr_job, wall0, ocr_inline)
    finally:
        if ocr_job is not None:
            ocr_job.wait()  # never leave the scan running after a failure elsewhere


def _runs(words: list[Any], gap_s: float = 0.05) -> list[dict[str, Any]]:
    """Consecutive words (no gap between them) as lines, for a report."""
    lines: list[dict[str, Any]] = []
    for w in sorted(words, key=lambda x: x.start):
        if lines and w.start - lines[-1]["end"] <= gap_s and w.source == lines[-1]["source"]:
            lines[-1]["end"], lines[-1]["text"] = w.end, lines[-1]["text"] + " " + w.text
        else:
            lines.append({"start": w.start, "end": w.end, "text": w.text, "source": w.source})
    return lines


def _transcribe_steps(args: argparse.Namespace, media: Path, out: Path, logs: Path, duration: float, audio: str,
                      chunks: str, stages: set[str], all_forced: bool, ocr_job: BackgroundStage | None,
                      wall0: float, ocr_inline: Callable[[], dict[str, Any]] | None = None) -> Path:
    """Everything after the audio is decoded and the background scan has started (or, with ``ocr_inline``, is to run
    after the alignment)."""
    from stt.asr import ASR_MODELS
    from stt.ocr import reclassify
    from stt.assemble import (
        CueOptions,
        assign_speakers,
        collect_words,
        merge_captions,
        on_screen_hints,
        smooth_speakers,
        snap_speaker_boundaries,
    )
    from stt.diarize import DIARIZER_OPTION_DEFAULTS, DIARIZERS, Diarization, local_model_dir, non_default_options
    from stt.textfix import collapse_repeats
    from stt.types import Segment

    diar_path = out / f"diarization.{args.diarizer}.json"
    diar_args = ["diarize", "--audio", audio, "--model", args.diarizer, "--out", str(diar_path),
                 "--device", args.device]
    for flag, value in (("--num-speakers", args.num_speakers), ("--min-speakers", args.min_speakers),
                        ("--max-speakers", args.max_speakers)):
        if value:
            diar_args += [flag, str(value)]
    wanted = {"median_filter": not args.diar_no_median_filter, "exclusive": args.diar_exclusive,
              "ahc_threshold": args.diar_ahc_threshold}
    local_dir = local_model_dir(DIARIZERS[args.diarizer])
    if local_dir:  # a different checkpoint must not reuse the cached turns
        wanted["model_dir"] = local_dir
    if args.diar_ahc_threshold != DIARIZER_OPTION_DEFAULTS["ahc_threshold"]:
        diar_args += ["--ahc-threshold", str(args.diar_ahc_threshold)]
    if args.diar_no_median_filter:
        diar_args.append("--no-median-filter")
    if args.diar_exclusive:
        diar_args.append("--exclusive")
    options_changed = diar_path.exists() and (
        load_json(diar_path).get("options") or {}) != non_default_options(wanted)
    if options_changed:
        log.info("[diarize] options differ from the cached ones; re-running with %s", non_default_options(wanted))
    diar_forced = all_forced or "diarize" in stages or options_changed
    diar_data = run_stage("diarize", DIARIZERS[args.diarizer].env, diar_args, diar_path, logs, diar_forced)
    diarize_s, prints_s, refine_s = diar_data.get("diarize_s"), None, None
    active_diar_path, diar_changed = diar_path, diar_forced
    regroup = bool(getattr(args, "regroup_turns", False))
    if args.refine_speakers != "none":
        refined_path = out / f"diarization.{args.diarizer}.refined.{model_cache_key(args.refine_speakers)}.json"
        refine_args = ["refine", "--audio", audio, "--diarization", str(diar_path), "--out", str(refined_path),
                       "--model", args.refine_speakers, "--margin", str(args.refine_margin), "--device", args.device]
        if regroup:
            refine_args.append("--regroup-turns")
        cached = (load_json(refined_path).get("refined") or {}) if refined_path.exists() else {}  # null: no record
        stale = refined_path.exists() and (
            cached.get("margin") != args.refine_margin or bool(cached.get("regroup", False)) != regroup
            or refined_path.stat().st_mtime < diar_path.stat().st_mtime)
        refine_forced = diar_forced or "refine" in stages or stale or not refined_path.exists()
        diar_data = run_stage("refine", "subs_env", refine_args, refined_path, logs, refine_forced)
        refine_s = diar_data.get("refine_s")
        log.info("[refine] %s", diar_data.get("refined"))
        active_diar_path, diar_changed = refined_path, diar_forced or refine_forced
    # prints (speakers.json / the voice bank) of the diarization the transcript uses: a refined one gets its own,
    # since the prints of the raw one describe speakers before the refinement (stt.worker run_prints)
    needs_prints = "prints" in stages or not diar_data.get("embeddings") or (
        active_diar_path != diar_path and diar_data.get("embeddings_source") != active_diar_path.name)
    if diar_data["turns"] and needs_prints:
        prints_args = ["prints", "--audio", audio, "--diarization", str(active_diar_path),
                       "--out", str(active_diar_path), "--device", args.device]
        diar_data = run_stage("prints", "subs_env", prints_args, active_diar_path, logs, True)
        prints_s = diar_data.get("prints_s")

    hotwords = None
    if args.hotwords_file:
        raw = re.split(r"[,\n]", Path(args.hotwords_file).read_text(encoding="utf-8"))
        hotwords = ", ".join(w.strip() for w in raw if w.strip())
    asr_forced = all_forced or "asr" in stages

    def asr_stage(model: str) -> tuple[Path, dict[str, Any]]:
        language = getattr(args, "language", "en")
        lang = "" if language == "en" else f".{language}"  # English keeps its old cache name
        path = out / f"asr.{model}{'@hw' if hotwords else ''}{lang}.json"  # biased results cached separately
        stage_args = ["asr", "--audio", audio, "--chunks", chunks, "--model", model, "--out", str(path),
                      "--device", args.device]
        if hotwords:
            stage_args += ["--hotwords", hotwords]
        if lang:
            stage_args += ["--language", language]
        return path, run_stage(f"asr.{model}", ASR_MODELS[model].env, stage_args, path, logs, asr_forced)

    asr_path, asr_data = asr_stage(args.asr)
    asr_models: dict[str, dict[str, Any]] = {}  # per model: times from its own json (the fused/aligned one has none)

    def note_asr(model: str, data: dict[str, Any]) -> None:
        asr_models[model] = {k: data.get(k) for k in ("load_s", "warmup_s", "transcribe_s", "peak_vram_mb")}

    note_asr(args.asr, asr_data)
    fuse_s: float | None = None
    reference_path = asr_path if any(seg.get("words") for seg in asr_data["segments"]) else None  # timed words anchor CTC times
    if args.fuse:
        from stt.fusion import fuse
        from stt.llm import OpenRouterClient

        hypotheses = {args.asr: [Segment.from_dict(s) for s in asr_data["segments"]]}
        for model in [m.strip() for m in args.fuse.split(",") if m.strip()]:
            model_path, model_data = asr_stage(model)
            hypotheses[model] = [Segment.from_dict(s) for s in model_data["segments"]]
            note_asr(model, model_data)
            if reference_path is None and any(seg.get("words") for seg in model_data["segments"]):
                reference_path = model_path  # Whisper: the first recognition with word times
        asr_path = out / "asr.fused.json"
        refuse = (asr_forced or "fuse" in stages or not asr_path.exists()
                  or load_json(asr_path).get("sources") != list(hypotheses))  # other models than cached
        if refuse:
            glossary = Path(args.glossary).read_text(encoding="utf-8") if args.glossary else ""
            client = OpenRouterClient(args.fuse_model)
            chunk_list = [tuple(c) for c in load_json(Path(chunks))]
            t0 = time.perf_counter()
            fused = fuse(chunk_list, hypotheses, client, glossary=glossary)
            save_json(asr_path, {"model": "fused", "sources": list(hypotheses), "llm": args.fuse_model,
                                 "fuse_s": round(time.perf_counter() - t0, 1), "usage": client.usage.to_dict(),
                                 "segments": [seg.to_dict() for seg in fused]})
            log.info("[fuse] %s -> %d chunks, %s", ", ".join(hypotheses), len(fused), client.usage.to_dict())
        asr_data = load_json(asr_path)
        fuse_s = asr_data.get("fuse_s")
    forced_aligned = False
    if asr_data["segments"] and not any(seg.get("words") for seg in asr_data["segments"]):
        # Text-only output (model or fusion): get word times from forced alignment.
        aligned_path = asr_path.with_name(asr_path.stem + f".aligned.{args.aligner}.json")
        align_args = ["align", "--audio", audio, "--asr", str(asr_path), "--out", str(aligned_path),
                      "--device", args.device, "--aligner", args.aligner]
        if args.fuse and args.aligner == "ctc" and reference_path is not None:  # Whisper's times anchor drifted CTC times
            align_args += ["--reference", str(reference_path)]
        realign = asr_forced or "align" in stages or "fuse" in stages or (
            aligned_path.exists() and aligned_path.stat().st_mtime < asr_path.stat().st_mtime)  # text changed
        asr_data = run_stage("align", "subs_env" if args.aligner == "ctc" else "stt_qwen_env", align_args,
                             aligned_path, logs, realign)
        forced_aligned = True

    ocr_data: dict[str, Any] | None = ocr_inline() if ocr_inline is not None else None  # one at a time

    voice_path = out / f"voice.{args.diarizer}.json"
    voice_args = ["voice", "--audio", audio, "--diarization", str(active_diar_path), "--out", str(voice_path),
                  "--device", args.device, "--threshold", str(args.gender_threshold)]
    # profiles of another diarization (older results: the raw one) or older than it are computed again
    voice_stale = voice_path.exists() and (
        load_json(voice_path).get("diarization", diar_path.name) != active_diar_path.name
        or (active_diar_path.exists() and voice_path.stat().st_mtime < active_diar_path.stat().st_mtime))
    voice_data = run_stage("voice", "subs_env", voice_args, voice_path, logs,
                           all_forced or "voice" in stages or diar_changed or voice_stale)

    if ocr_job is not None:
        ocr_data = ocr_job.join()

    # ---- assemble
    from stt.speech_filter import filter_segments, snap_words_to_speech

    diarization = Diarization.from_dict(diar_data)
    options = CueOptions(max_gap_s=args.max_gap, max_gap_mid_s=args.max_gap_mid, max_duration_s=args.max_cue_duration,
                         max_chars=args.max_chars, fragment_words=args.fragment_words, max_join_s=args.max_join)
    segments, loop_words = collapse_repeats([Segment.from_dict(s) for s in asr_data["segments"]])
    if loop_words:
        log.info("Repetition guard removed %d looped words", loop_words)
    ref_segments: list[Segment] | None = None
    if forced_aligned and reference_path is not None and reference_path.exists():
        ref_segments = [Segment.from_dict(s) for s in load_json(reference_path).get("segments") or []]
    allow_music = not forced_aligned or bool(ref_segments)
    audio_tags: dict[int, dict[str, float]] | None = None
    tagged_spans: list[tuple[float, float, dict[str, float]]] | None = None
    if getattr(args, "audio_tagger", False) and allow_music:
        audio_tags = tag_music_candidates(args, out, logs, audio, segments, diarization,
                                          all_forced or "acoustic" in stages)
        if audio_tags:
            tagged_spans = [(segments[i].start, segments[i].end, sc)
                            for i, sc in audio_tags.items() if 0 <= i < len(segments)]
    segments, dropped_music = filter_segments(
        segments,
        diarization,
        duration,
        allow_music=allow_music,
        reference_segments=ref_segments,
        audio_tags=audio_tags,
        music_max_score=0.40 if forced_aligned else 0.65,
        ghost_score=0.25 if forced_aligned else 0.50,
    )
    filter_report = out / "speech_filter.json"
    if dropped_music:
        save_json(filter_report, {"dropped": dropped_music})
        log.info("Speech filter dropped %d music/hallucination segment(s): %s", len(dropped_music),
                 ", ".join(f"{d['reason']}@{d['start']:.1f}s" for d in dropped_music[:6]))
    elif filter_report.exists():
        filter_report.unlink()
    words = collect_words(segments)
    loaded_audio: Any = None  # audio.wav when a step below has read it, reused for acoustic.json
    if not forced_aligned and words:
        from stt.audio import SAMPLE_RATE, read_wav

        wav = read_wav(out / "audio.wav") if (out / "audio.wav").exists() else None
        loaded_audio = wav
        words, snap_stats = snap_words_to_speech(words, diarization, wav, sample_rate=SAMPLE_RATE)
        if any(snap_stats.values()):
            log.info("[speech-snap] %s", snap_stats)
    screen_items: list[dict[str, Any]] = []
    if ocr_data:
        # rules may have changed since the (slow) scan; the spoken words help to repair the OCR text
        ocr_data = reclassify(ocr_data, [w.text for w in words])
        caption_decisions: list[dict[str, Any]] = []
        words, ocr_stats = merge_captions(words, ocr_data["captions"], decisions=caption_decisions)
        log.info("On-screen captions: %s", ocr_stats)
        from stt.ocr_repair import proper_names
        from stt.onscreen import collect

        screen_items = collect(ocr_data, caption_decisions, offset=args.start,
                               names=proper_names(w.text for w in words))
        save_json(out / "onscreen.json", screen_items)
        log.info("On-screen items: %d -> %s", len(screen_items), out / "onscreen.json")
    elif (out / "onscreen.json").exists():
        (out / "onscreen.json").unlink()  # left over from a run with OCR
    fill_stats: dict[str, Any] = {}
    if args.subtitles and args.fill_subtitles:  # lines the captioner wrote where the recognition heard nothing
        from stt import fill

        sub_words, sub_stats = fill.from_subtitles(Path(args.subtitles), words, start_s=args.start or 0.0, end_s=duration,
                                                edges=args.fill_edges)
        words = sorted(words + sub_words, key=lambda w: w.start)
        fill_stats["subtitles"] = sub_stats
        save_json(out / "fill.subtitles.json", {"stats": sub_stats, "lines": _runs(sub_words)})
        log.info("[fill] subtitles: %s", sub_stats)
    if args.fill != "none":  # shouts the main recognition missed: words for stretches with speech but no words
        from stt import fill
        from stt.audio import read_wav

        fill_words, whisper_stats = fill.run(out, read_wav(out / "audio.wav"), words, model=args.fill, device=args.device,
                                             logs=logs, force=all_forced or "fill" in stages or asr_forced,
                                             min_s=args.fill_min_s, min_score=args.fill_min_score, runner=run_stage)
        words = sorted(words + fill_words, key=lambda w: w.start)
        fill_stats.update(whisper_stats)
        log.info("[fill] %s", whisper_stats)
    else:
        for name in ("asr.fill.json", "fill.json", "fill.chunks.json"):
            (out / name).unlink(missing_ok=True)  # left over from a run with --fill
    words = assign_speakers(words, diarization, options)
    own_labels = [w.speaker for w in words]
    word_hints: Any = None  # existing subtitles (--subtitles): who speaks, pinned to the words
    sub_info: Any = None
    hints_path = out / "subtitle_hints.json"
    if args.subtitles:
        from stt.subtitle_hints import build_hints
        from stt.tribes import guard_names

        cast = load_json(Path(args.cast)) if args.cast and Path(args.cast).exists() else None
        word_hints, sub_info = build_hints(Path(args.subtitles), words, args.start,
                                           nonpersons=guard_names(args.nonpersons, args.nonperson_extra, cast), cast=cast,
                                           short_repair=args.short_hint_repair)
    elif hints_path.exists():
        hints_path.unlink()  # left over from a run with subtitles
    if args.word_speakers == "viterbi":
        from stt.audio import read_wav
        from stt.boundaries import RelabelParams, relabel_words
        from stt.refine_speakers import make_embedder

        params = RelabelParams(model=args.word_speakers_model, window_s=args.word_window,
                               switch_penalty=args.word_switch_penalty, prior=args.word_prior,
                               change_prior=args.word_change_prior, passes=args.word_passes,
                               turn_bonus=args.subtitle_turn_bonus)

        class _LazyEmbedder:  # the model is loaded once, and only when some embeddings are not cached
            model: Any = None

            def batch(self, windows: Any) -> Any:
                if self.model is None:
                    self.model = make_embedder(params.model, args.device)
                return self.model.batch(windows)

        words, relabel_stats = relabel_words(words, read_wav(out / "audio.wav"), _LazyEmbedder(), params,
                                             cache=out / f"words.emb.{model_cache_key(params.model)}.npz", hints=word_hints)
        log.info("[word-speakers] %s", relabel_stats)
    elif word_hints is not None and word_hints.persons:  # no Viterbi: named lines still take their person's state
        from stt.boundaries import plan_states, restore_fixed

        plan_states(words, own_labels, word_hints, {s for s in own_labels if s is not None})
        words = restore_fixed(words, word_hints.fixed)
    if args.word_smooth == "full":
        words = smooth_speakers(words, options)
    elif args.word_smooth == "snap":
        words = snap_speaker_boundaries(words, options.snap_words)
    if word_hints is not None and word_hints.fixed:
        from stt.boundaries import restore_fixed

        words = restore_fixed(words, word_hints.fixed)  # smoothing must not undo a named line
    team = {}
    if getattr(args, "team_cards", False):  # show.card_kind "team": "Rob & Brennan" is two candidates, not one name
        team = {"team_cards": True, "member_genders": cast_genders(Path(args.cast)) if args.cast else {},
                "speaker_genders": {v["speaker"]: v.get("gender") for v in voice_data["speakers"]}}
    hints = (on_screen_hints(ocr_data, words, diarization, screen_items=screen_items, offset=args.start or 0.0, **team)
             if ocr_data else {})
    named_by_subtitles: dict[str, str] = {}
    if word_hints is not None and sub_info is not None:
        from stt.subtitle_hints import evidence, report, subtitle_persons

        for state, items in evidence(word_hints, sub_info).items():
            hints[state] = items + hints.get(state, [])
        named_by_subtitles = subtitle_persons(word_hints, sub_info)
        save_json(hints_path, report(word_hints, sub_info, words, own_labels))
    voices = {v["speaker"]: v for v in voice_data["speakers"]}
    offset = args.start
    cues, ids, records = assemble_cues(words, diarization, options, offset=offset,
                                       gender_of=lambda label: voices.get(label, {}).get("gender", "unknown"),
                                       extra_labels=diarization.speakers)  # speakers without recognized words go last
    write_transcript(out, records, words, ids, offset)

    speakers = []
    for label, sid in sorted(ids.items(), key=lambda kv: kv[1]):
        own = [c for c in cues if c.speaker == label]
        voice = voices.get(label, {})
        speakers.append(
            {
                "id": sid,
                "diarizer_label": label,
                "name": None,
                "gender": voice.get("gender", "unknown"),
                "gender_source": "voice" if voice.get("gender", "unknown") != "unknown" else None,
                "gender_conf": voice.get("gender_conf"),
                "age": voice.get("age"),
                "p_child": voice.get("p_child"),
                "speech_s": voice.get("speech_s"),
                "clean_s": voice.get("clean_s"),
                "cues": len(own),
                "words": sum(len(c.words) for c in own),
                "first_seen": round(own[0].start + offset, 3) if own else None,
                "sample": own[0].text[:120] if own else None,
                "on_screen": hints.get(label, []),
                **({"subtitle_person": named_by_subtitles[label]} if label in named_by_subtitles else {}),
                "embedding": diarization.embeddings.get(label),
            }
        )
    save_json(out / "speakers.json", speakers)
    if getattr(args, "acoustic", True):
        write_acoustic(out, records, offset, loaded_audio,
                       tagger_by_index=_tagger_for_records(records, offset, tagged_spans))
    else:
        (out / "acoustic.json").unlink(missing_ok=True)

    ocr_s = ocr_data.get("ocr_s") if ocr_data else None
    transcribe_s = [m["transcribe_s"] for m in asr_models.values() if m["transcribe_s"] is not None]
    timings = {
        "audio_s": round(duration, 1),
        "diarize_s": diarize_s,
        "prints_s": prints_s,
        "refine_s": refine_s,
        "asr_s": round(sum(transcribe_s), 3) if transcribe_s else None,  # inference of all models, loading apart
        "asr_models": asr_models,
        "fuse_s": fuse_s,
        "align_s": asr_data.get("align_s"),
        "ocr_s": ocr_s,
        "fill_s": fill_stats.get("fill_s"),
        "fill": {k: fill_stats.get(k) for k in ("stretches", "stretch_s", "words", "subtitles")} if fill_stats else None,
        "voice_s": voice_data.get("run_s"),
        "ocr_hidden_s": round(ocr_job.hidden_s, 1) if ocr_job is not None else 0.0,  # OCR time behind other steps
        "ocr_parallel": ocr_job is not None,  # False: after the alignment (gpu.parallel, or no OCR)
        "transcribe_wall_s": round(time.perf_counter() - wall0, 1),
        "vram_mb": {"diarize": diar_data.get("peak_vram_mb"),
                    "asr": max((m["peak_vram_mb"] or 0 for m in asr_models.values()), default=0) or None,
                    "voice": voice_data.get("peak_vram_mb"), "ocr": ocr_data.get("peak_vram_mb") if ocr_data else None},
    }
    save_json(out / "timings.json", timings)
    unassigned = sum(1 for r in records if r["speaker"] is None)
    log.info(
        "%d cues, %d speakers (%s), %d overlapped, %d without speaker -> %s",
        len(records), len(speakers), ", ".join(f"{s['id']}:{s['gender'][0]}" for s in speakers),
        sum(r["overlap"] for r in records), unassigned, out / "subs.en.json",
    )
    return out / "subs.en.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Speaker-attributed English transcription of a video/audio file")
    parser.add_argument("media", help="Video or audio file")
    parser.add_argument("--out", required=True, help="Output directory (stage results are cached here)")
    parser.add_argument("--asr", default="whisper-large-v3", help="ASR model (see stt/asr.py ASR_MODELS)")
    parser.add_argument("--language", default="en",
                        help="Language of the speech (ISO 639-1, show.source_lang); only Whisper takes another than en")
    parser.add_argument("--diarizer", default="pyannote-community-1", help="Diarizer (see stt/diarize.py DIARIZERS)")
    parser.add_argument("--diar-no-median-filter", action="store_true",
                        help="DiariZen: no median filter on the segmentation (sharper speaker boundaries)")
    parser.add_argument("--diar-exclusive", action="store_true",
                        help="DiariZen: also derive exclusive (one speaker per frame) turns")
    parser.add_argument("--diar-ahc-threshold", type=float, default=0.5,
                        help="DiariZen: AHC threshold before VBx (lower: more clusters)")
    parser.add_argument("--start", type=float, default=0.0, help="Process from this time, seconds")
    parser.add_argument("--duration", type=float, default=None, help="Process this many seconds")
    parser.add_argument("--num-speakers", type=int, default=None, help="Exact number of speakers, if known")
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--gender-threshold", type=float, default=0.7, help="Min confidence, else 'unknown'")
    def _embedder_type(*, allow_none: bool) -> Any:
        def check(value: str) -> str:
            if valid_embedder_name(value, allow_none=allow_none):
                return value
            allowed = (("none",) if allow_none else ()) + EMBEDDER_NAMES
            raise argparse.ArgumentTypeError(
                f"invalid speaker model {value!r} (choose from {', '.join(allowed)}, or join models with '+')"
            )
        return check

    parser.add_argument("--refine-speakers", default="none", type=_embedder_type(allow_none=True),
                        help=f"Re-assign diarized turns that sound clearly like another speaker (stt.refine_speakers). "
                             f"Models: none, {', '.join(EMBEDDER_NAMES)}; join with '+' for an ensemble")
    parser.add_argument("--refine-margin", type=float, default=0.1,
                        help="How much closer to the other speaker a turn must sound to move")
    parser.add_argument("--regroup-turns", action="store_true",
                        help="With --refine-speakers: cluster the diarized turns again by voice first "
                             "(stt.refine_speakers.regroup_turns; off by default)")
    parser.add_argument("--word-speakers", default="none", choices=["none", "viterbi"],
                        help="Relabel words by a Viterbi pass over per-word speaker embeddings (stt.boundaries)")
    parser.add_argument("--word-speakers-model", default="resnet293", type=_embedder_type(allow_none=False),
                        help=f"Embedding model for --word-speakers. Models: {', '.join(EMBEDDER_NAMES)}; "
                             f"join with '+' for an ensemble")
    parser.add_argument("--word-switch-penalty", type=float, default=0.3,
                        help="Cost of a different speaker on consecutive words")
    parser.add_argument("--word-prior", type=float, default=0.0, help="Bonus for the diarizer's own label")
    parser.add_argument("--word-change-prior", type=float, default=0.15,
                        help="Bonus for a speaker change where the diarizer has one")
    parser.add_argument("--word-window", type=float, default=1.0, help="Audio window per word, seconds")
    parser.add_argument("--word-passes", type=int, default=1, help="Passes re-estimating centroids")
    parser.add_argument("--word-smooth", default="full", choices=["full", "snap", "none"],
                        help="Sentence-level speaker smoothing after the word labels: majority + snapping "
                             "(default), snapping to sentence ends only, or none")
    parser.add_argument("--subtitles", default=None,
                        help="Existing English subtitles of the episode (stt.subtitles.find_subtitles): named lines "
                             "(\"NAME:\") fix who speaks, \">>\" marks reward a speaker change there")
    parser.add_argument("--subtitle-turn-bonus", type=float, default=0.3,
                        help="Bonus for a speaker change where the subtitles open another voice (>> marks)")
    parser.add_argument("--short-hint-repair", action="store_true",
                        help="Find the words of short named subtitle lines again (stt.subtitle_hints.repair_short_lines)")
    parser.add_argument("--team-cards", action="store_true",
                        help="Name cards of two people (\"Rob & Brennan\") are team evidence (show.card_kind team)")
    parser.add_argument("--cast", default=None,
                        help="Season cast (stt.cast): its tribes are no persons in subtitle labels (--nonpersons)")
    parser.add_argument("--hotwords-file", default=None,
                        help="Names/terms for ASR biasing (e.g. hotwords.txt from stt.glossary)")
    parser.add_argument("--fuse", default=None,
                        help="Extra ASR models to fuse with --asr by an LLM, e.g. cohere-transcribe,qwen3-asr-1.7b")
    parser.add_argument("--fuse-model", default="openai/gpt-6-luna", help="OpenRouter model for --fuse")
    parser.add_argument("--glossary", default=None, help="glossary.txt (stt.glossary) used by --fuse")
    parser.add_argument("--aligner", default="ctc", choices=["ctc", "qwen"],
                        help="Word times for text-only ASR/fusion: wav2vec2 CTC (default) or Qwen3-ForcedAligner")
    parser.add_argument("--no-ocr", dest="ocr", action="store_false",
                        help="Skip on-screen text (captions for hard-to-hear speech, name cards)")
    parser.add_argument("--gpu-parallel", choices=list(gpu_budget.MODES), default="auto",
                        help="Scan on-screen text beside the GPU models: auto = only if the card has room for it "
                             "(else one at a time), on = always, off = never")
    parser.add_argument("--ocr-fps", type=float, default=2.0, help="Frames per second scanned for on-screen text")
    parser.add_argument("--fill", default="none",
                        help="Second recognition pass on stretches with speech but no words (stt.fill): ASR model or none")
    parser.add_argument("--fill-min-s", type=float, default=1.0, help="Shortest stretch for --fill, seconds")
    parser.add_argument("--fill-min-score", type=float, default=0.7, help="Lowest mean word probability --fill keeps")
    parser.add_argument("--fill-subtitles", action="store_true",
                        help="With --subtitles: insert the subtitle lines the recognition heard nothing of (stt.fill)")
    parser.add_argument("--fill-edges", action="store_true",
                        help="With --fill-subtitles: complete partly recognised subtitle lines with their missing "
                             "first/last words")
    parser.add_argument("--max-gap", type=float, default=0.8, help="Pause (s) after a sentence that starts a new cue")
    parser.add_argument("--max-gap-mid", type=float, default=1.0, help="Pause (s) inside a sentence that starts a new cue")
    parser.add_argument("--fragment-words", type=int, default=2,
                        help="Keep a phrase together over a pause (up to --max-join) that would split off this many "
                             "words or fewer (0: off)")
    parser.add_argument("--max-join", type=float, default=4.0, help="Longest pause (s) --fragment-words bridges")
    parser.add_argument("--max-cue-duration", type=float, default=7.0)
    parser.add_argument("--max-chars", type=int, default=120)
    from stt.acoustic import DEFAULT_TAGGER_MODEL

    parser.add_argument("--no-acoustic", dest="acoustic", action="store_false",
                        help="Do not write acoustic.json (acoustic profile of every cue, fast CPU measurements)")
    parser.add_argument("--audio-tagger", action="store_true",
                        help="Confirm sung lines and protect speech over music with an audio tagger (AST)")
    parser.add_argument("--tagger-model", default=DEFAULT_TAGGER_MODEL,
                        help="Hugging Face model for --audio-tagger")
    parser.add_argument(
        "--force",
        nargs="*",
        choices=["all", "audio", "diarize", "refine", "prints", "asr", "fuse", "align", "ocr", "voice", "fill",
                 "acoustic"],
        help="Recompute these cached stages (bare --force: all)",
    )
    from stt.tribes import add_guard_args

    add_guard_args(parser)
    args = parser.parse_args(argv)
    if args.language != "en":
        from stt.shows import ENGLISH_ONLY_ASR

        if args.asr in ENGLISH_ONLY_ASR or args.fuse:
            parser.error(f"--language {args.language}: --asr {args.asr} / --fuse are English-only here; "
                         "use --asr whisper-large-v3 without --fuse")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    transcribe(args)


if __name__ == "__main__":
    main()
