"""ESpeech F5-TTS (ESpeech-TTS-1_RL-V2) behind the ``Engine`` protocol: lines in cloned voices.

A voice is a reference clip (WAV + transcript in ``<name>.txt`` next to it, as written by
``stt.voice_bank --export``); the dubbing script gives every line its speaker's clip as
``<path>#<content hash>`` (``voice_id``), so a new clip under the same name changes the script and
the voice-over is redone. Text
preparation is the Vosk one (rule-based expansion, RUAccent stress with ``+``, which ESpeech
reads). Each line is synthesised at a natural length (``target_syl_per_sec``), heard by GigaAM
and retried with other seeds when a word is missing or garbled (``verify.attempts``) or, with
``listen_stress``, when a word whose stress was checked is said with another one.

F5 needs its own packages (``f5_env``, ``bash scripts/setup_envs.sh f5``); the synthesis runs
there as ``voiceover.f5_worker``, once per voice-over run, with one model load.

Speakers without a reference get a fallback voice per gender: a Vosk sentence that F5 clones
(``fallback_references``), or (since 28.10, the user's choice) a TeraTTS voice: a line whose voice
is ``teratts:<voice>`` (``ru_f1+ru_f2``, ``ru_m5``) is synthesised by TeraTTS with the engine's
``teratts`` settings, in its own cache; the track mixes the two (clips are resampled when placed).
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from stt import progress
from stt.donor_cast import is_ref_spec, resolve_voice_spec
from stt.runner import ENV_WORKERS, run_worker, worker_python
from voiceover.engine import (PROVENANCE_FIELDS, TERATTS, PreparedText, SynthResult, VoskEngine, _sha256_file,
                              cache_key, postprocess_wav, read_cache_entry, write_cache_entry)
from voiceover.stress_listen import listened
from voiceover.text import syllables

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_POLL_S = 2.0  # how often the parent counts the lines the F5 worker has finished
FALLBACK_TEXT = "Сегодня на острове снова жарко, и всех ждёт непростое испытание. Посмотрим, кто справится лучше."


def voice_id(path: str | Path) -> str:
    """A reference clip as a voice: its path plus a hash of the clip and its transcript."""
    import hashlib

    path = Path(path)
    text = path.with_suffix(".txt")
    digest = hashlib.sha256((_sha256_file(path) + (text.read_text(encoding="utf-8") if text.exists() else ""))
                            .encode("utf-8")).hexdigest()
    return f"{path}#{digest[:12]}"


def clip_path(voice: str) -> str:
    return voice.split("#", 1)[0]


def vosk_reference(folder: Path, model_path: Path, label: str, voice: int) -> str:
    """``fallback_<label>_vosk<voice>.wav`` (+ ``.txt``): a Vosk voice saying one sentence, for F5 to clone."""
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / f"fallback_{label}_vosk{voice}.wav"
    if not wav.exists():
        subprocess.run([str(REPO_ROOT / "subs_env/bin/python"), "-m", "synthesize.synthesize_cli",
                        "--text", FALLBACK_TEXT, "--model", str(model_path), "--voice", str(voice),
                        "--output", str(wav), "--output-sample-rate", "24000"],
                       cwd=REPO_ROOT, check=True, capture_output=True)
        audio, rate = sf.read(str(wav), dtype="float32")
        sf.write(str(wav), np.concatenate([audio, np.zeros(rate, dtype=np.float32)]), rate)  # F5 wants 1 s of silence
        wav.with_suffix(".txt").write_text(FALLBACK_TEXT.replace("ё", "е") + "\n", encoding="utf-8")
    return str(wav)


def fallback_references(folder: Path, model_path: Path, voices: dict[str, int]) -> dict[str, str]:
    """``{gender: wav}``: a Vosk voice per gender saying one sentence, for F5 to clone."""
    return {gender: vosk_reference(folder, model_path, gender, voice) for gender, voice in voices.items()}


def standin_voice(spec: str, folder: Path, model_path: Path, *, donors_dir: Path | None = None) -> str:
    """A stand-in pool entry as a line voice: ``teratts:<voice>`` as is, ``vosk:<id>`` as the cloned Vosk
    sentence, ``ref:<donor_id>`` as that donor's clip of the library in ``donors_dir`` (default
    ``models/espeech_donors``), anything else is the path of a reference WAV (transcript ``.txt`` beside it)."""
    if is_ref_spec(spec):
        return resolve_voice_spec(spec, donors_dir=donors_dir)
    if spec.startswith(TERATTS):
        return spec
    if spec.startswith("vosk:"):
        return voice_id(vosk_reference(folder, model_path, "standin", int(spec.split(":", 1)[1])))
    return voice_id(spec)


class F5Engine(VoskEngine):
    """Cloned voices: ``voice`` (and per-line voices) are reference WAV paths."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.repo = str(config.get("model", "ESpeech/ESpeech-TTS-1_RL-V2"))
        self.nfe = int(config.get("nfe", 32))
        self.voice = str(config.get("voice", ""))  # type: ignore[assignment]
        self.base_rate = float(config.get("base_rate", 1.0))  # calibration probes it like Vosk's speech rate
        self.device = str(config.get("device", "cuda"))
        self.target_syl_per_sec = float(config.get("target_syl_per_sec", 5.0))
        verify = {"enabled": True, "attempts": 3, **dict(config.get("verify", {}))}
        self.attempts = int(verify["attempts"]) if verify["enabled"] else 1
        # F5 swallows short words ("и", "в", "да"), mostly the first one; the speech check does not
        # flag words under 3 letters. Measured on 300 S29 lines (150 that had lost a word): a dash
        # before the text, 0.3 s more length and another take when a word is not heard took the
        # lines that lose a word from 40% to 19% and character errors from 2.3% to 0.85%, at ~1.5x
        # the takes (normal lines +10%); dash or length alone made normal lines worse.
        self.prefix = str(config.get("prefix", "— "))
        self.slack_s = float(config.get("slack_s", 0.3))
        self.retry_lost_words = bool(config.get("retry_lost_words", True))
        self.listen_stress = bool(config.get("listen_stress", True))  # takes heard for the checked words' stress
        # torch.compile of the DiT in the worker: faster synthesis, ~40 s to compile per run, audio not bit for bit
        self.compile = bool(config.get("compile", False))
        # acoustic check of every take in the worker (voiceover.audio_quality): "retry" takes again within the attempts
        # when a take is clean by text but has a noise tail / click / clipping / silence, "report" only records it.
        # Not part of the cache identity: it changes only which new take is kept, cached takes stay valid.
        self.audio_check = str(config.get("audio_check", "retry"))
        if self.audio_check not in ("retry", "report", "off"):
            raise ValueError(f"F5 audio_check must be retry, report or off, got {self.audio_check!r}")
        # rescue ladder in the worker for lines whose ordinary takes all have a flag (voiceover.f5_worker.rescue_steps).
        # On by default after M3 blind listening (30.11: 82% vs 47% on flagged lines, 90% on stress/controls). Like
        # audio_check not part of the cache identity: clean takes never run it, cached takes stay valid.
        self.rescue = bool(config.get("rescue", True))
        # optional second-stage rescue fallback (Misha24-10/F5-TTS_RUSSIAN v2, CC-BY-NC-4.0): off by default, loaded
        # lazily at batch end only for rare lines that stay flagged after ESpeech's rescue ladder. Not part of the
        # cache identity: already-cached takes (including previously cached flagged ones) stay valid and are not
        # invalidated when toggled; it applies when lines are synthesized.
        self.rescue_fallback = bool(config.get("rescue_fallback", False))
        fb_attempts_raw = config.get("rescue_fallback_attempts", 3)
        if isinstance(fb_attempts_raw, bool) or not isinstance(fb_attempts_raw, int) or fb_attempts_raw < 1:
            raise ValueError(f"F5 rescue_fallback_attempts must be a positive integer, got {fb_attempts_raw!r}")
        self.rescue_fallback_attempts = fb_attempts_raw
        self.rescue_fallback_model: str | None = (
            str(config["rescue_fallback_model"]) if config.get("rescue_fallback_model") else None
        )
        self.rescue_fallback_checkpoint: str | None = (
            str(config["rescue_fallback_checkpoint"]) if config.get("rescue_fallback_checkpoint") else None
        )
        self.rescue_fallback_vocab: str | None = (
            str(config["rescue_fallback_vocab"]) if config.get("rescue_fallback_vocab") else None
        )
        self.python = worker_python(ENV_WORKERS["f5"],
                                    Path(str(config.get("python", REPO_ROOT / "f5_env" / "bin" / "python"))))
        self.normalization = dict(config.get("normalization", {}))
        self.trim = dict(config.get("trim", {}))
        self._identity: dict[str, Any] | None = None
        self._progress_base = (0, 0)  # (lines finished before the worker starts, lines of the synthesis)
        self._accentizer: Any = None
        self.teratts_config = dict(config.get("teratts", {}))  # for teratts:<voice> lines
        self._teratts: Any = None
        # ``strict_native`` (set by ``fallback: "donor"``): every line is said by ESpeech itself; a TeraTTS voice is
        # an error, never a silent fallback. ``donors_dir``: the library of ``ref:<donor_id>`` voices. Neither is
        # part of the cache identity: they do not change the audio of a line that is synthesised.
        self.strict_native: bool = bool(config.get("strict_native", False) or config.get("fallback") == "donor")
        self.donors_dir: Path | None = Path(str(config["donors_dir"])) if config.get("donors_dir") else None
        self._refs: dict[str, str] = {}  # ref:<donor_id> -> <wav>#<hash>
        if self.strict_native and self.voice.startswith(TERATTS):
            raise ValueError(f"F5Engine strict_native mode rejects TeraTTS default voice: {self.voice!r}")
        if is_ref_spec(self.voice):
            self.voice = self._native(self.voice)  # type: ignore[assignment]
        if not self.voice.startswith(TERATTS) and not Path(clip_path(self.voice)).is_file():
            raise FileNotFoundError(f"F5 default voice (reference WAV) not found: {self.voice!r}")

    def synth_identity(self) -> dict[str, Any]:
        return {"engine": "f5", "model": self.repo, "nfe": self.nfe, "target_syl_per_sec": self.target_syl_per_sec,
                "base_rate": self.base_rate, "attempts": self.attempts, "trim": dict(self.trim),
                "worker": 3,  # bump when voiceover.f5_worker changes the audio (2: leaked reference cut off,
                # 3: the cut only when it checks better)
                **({"prefix": self.prefix, "slack_s": self.slack_s, "retry_lost_words": self.retry_lost_words}
                   if (self.prefix, self.slack_s, self.retry_lost_words) != ("", 0.0, False) else {}),
                **({"compile": True} if self.compile else {}),  # other GPU kernels: other takes
                "voice": self._voice_key(self.voice)}

    @staticmethod
    def _voice_key(voice: str) -> str:
        """The clip's path and content: another clip under the same name is another voice."""
        return voice if voice.startswith(TERATTS) else voice_id(clip_path(voice))

    def _native(self, voice: str) -> str:
        """``ref:<donor_id>`` as the donor's clip (``<wav>#<hash>``); any other voice as is."""
        if not is_ref_spec(voice):
            return voice
        if voice not in self._refs:
            self._refs[voice] = resolve_voice_spec(voice, donors_dir=self.donors_dir)
        return self._refs[voice]

    def _voice(self, row: PreparedText) -> str:  # type: ignore[override]
        return self.voice if row.voice is None else self._native(str(row.voice))

    def duration(self, text: str) -> float:
        """Natural length of a line at the target speech rate times ``base_rate`` (seconds)."""
        return max(0.6, syllables(text) / (self.target_syl_per_sec * self.base_rate) + 0.25)

    def synthesize_many(self, prepared: list[PreparedText], cache_dir: Path, workers: int = 1) -> list[SynthResult]:
        if self.strict_native:  # TeraTTS is never loaded: a line that asks for it is a mistake of the script
            for row in prepared:
                if self._is_teratts(row):
                    raise ValueError(f"F5Engine strict_native mode rejects TeraTTS cue {row.cue_id!r} ({row.voice!r})")
            return self._synthesize_f5(prepared, cache_dir)
        # people without a clip: TeraTTS voices, the rest cloned by F5
        return self._with_teratts(prepared, cache_dir, lambda rows: self._synthesize_f5(rows, cache_dir))

    def _synthesize_f5(self, prepared: list[PreparedText], cache_dir: Path) -> list[SynthResult]:
        if not prepared:
            return []
        cache_dir = cache_dir / self.synth_identity_sha()[:16]
        cache_dir.mkdir(parents=True, exist_ok=True)
        keys: dict[str, str] = {}
        entries: dict[str, dict[str, Any]] = {}
        todo: dict[str, dict[str, Any]] = {}
        relisten: dict[str, dict[str, Any]] = {}  # cached takes to hear for their stress
        voice_keys = {v: self._voice_key(v) for v in {self._voice(row) for row in prepared}}
        for row in prepared:
            voice = self._voice(row)
            key = cache_key(row.tts_text, voice_keys[voice])
            keys[row.cue_id] = key
            if key in entries or key in todo:
                continue
            meta = cache_dir / f"{key}.json"
            listen = self._listen_here(row.tts_text) if self.attempts > 1 else []
            cached = None
            entry = read_cache_entry(meta, cache_dir / f"{key}.wav")
            if entry is not None and entry.get("tts_text") == row.tts_text and not entry.get("error"):
                if not listen or listened(entry, listen):
                    entries[key] = entry
                    continue
                cached = entry  # taken before its stress was heard: heard once, redone only if wrong
            ref = clip_path(voice)
            todo[key] = {"key": key, "text": row.tts_text, "ref_wav": ref,
                         "ref_text": Path(ref).with_suffix(".txt").read_text(encoding="utf-8").strip(),
                         "duration": round(self.duration(row.tts_text), 3), "out_wav": str(cache_dir / f"{key}.wav"),
                         **({"listen": listen} if listen else {})}
            if cached is not None:
                todo[key].update(take_wav=str(cache_dir / f"{key}.wav"), take_seed=int(cached.get("seed", 1234)))
                relisten[key] = cached
        resumed = 0  # lines an interrupted worker finished (WAV + take, no cache entry yet)
        for key, item in todo.items():
            take = cache_dir / f"{key}.take.json"
            wav_path = Path(item["out_wav"])
            if take.exists() and wav_path.exists():
                try:
                    meta = json.loads(take.read_text(encoding="utf-8"))
                    if not isinstance(meta, dict):
                        raise ValueError("take marker must be an object")
                    if self.rescue_fallback and meta.get("fallback_pending"):
                        # interrupted before pass-2 fallback completed: re-run this line cleanly
                        take.unlink(missing_ok=True)
                        continue
                    expected_sha = meta.get("wav_sha")
                    if expected_sha is not None and _sha256_file(wav_path)[:16] != expected_sha:
                        # interrupted between WAV replace and metadata rewrite: never pair stale meta with new audio
                        take.unlink(missing_ok=True)
                        continue
                    item["result"] = meta
                    resumed += 1
                except (OSError, ValueError):  # half written when the computer stopped: this line is done again
                    take.unlink(missing_ok=True)
        log.info("synthesis: %d distinct texts, %d cached, %d to synthesize (F5, %d voices)%s%s",
                 len(entries) + len(todo), len(entries) + len(relisten), len(todo) - resumed - len(relisten), len(voice_keys),
                 f", {resumed} finished by an interrupted run" if resumed else "",
                 f", {len(relisten)} cached to hear for their stress" if relisten else "")
        total = len(entries) + len(todo)
        finished = len(entries) + resumed  # lines done before the worker starts (cached takes to hear are not)
        progress.tick(finished, total, "lines")
        if len(todo) > resumed:
            self._progress_base = (finished, total)
            self._run_worker([item for item in todo.values() if "result" not in item], cache_dir)
        for key, item in todo.items():
            wav = Path(item["out_wav"])
            result = item.get("result") or {"error": "no result from the F5 worker"}
            if (result.get("error") or not wav.exists()) and key in relisten and wav.exists():
                log.warning("stress hearing failed, cached take kept: %s", result.get("error"))
                entries[key] = relisten[key]
                continue
            if result.get("error") or not wav.exists():
                entry = {"path": str(wav), "sha256": "", "raw_sec": 0.0, "speech_sec": 0.0, "edge_trimmed_ms": 0,
                         "reduced_pauses": 0, "error": result.get("error"), "tts_text": item["text"]}
            else:
                raw_sec, speech_sec, edge_ms, reduced = postprocess_wav(wav, self.trim)
                entry = {"path": str(wav), "sha256": _sha256_file(wav), "raw_sec": raw_sec, "speech_sec": speech_sec,
                         "edge_trimmed_ms": edge_ms, "reduced_pauses": reduced, "error": None, "tts_text": item["text"],
                         "voice": item["ref_wav"],
                         **{k: result[k] for k in ("seed", "takes", "check", "stress", "audio_flags", "rescue_step")
                            if k in result}}
                write_cache_entry(cache_dir / f"{key}.json", entry)
                (cache_dir / f"{key}.take.json").unlink(missing_ok=True)
            entries[key] = entry
        results = []
        for row in prepared:
            entry = entries[keys[row.cue_id]]
            fields = {name: entry.get(name) for name in SynthResult.__dataclass_fields__
                      if name != "cue_id" and name not in PROVENANCE_FIELDS}
            results.append(SynthResult(cue_id=row.cue_id, **fields, synth_backend="f5",
                                       synth_voice=clip_path(self._voice(row))))
        return results

    def _run_worker(self, items: list[dict[str, Any]], cache_dir: Path) -> None:
        """Run the F5 worker on ``items``; while it runs, report how many lines it has finished (the lines whose
        ``<key>.take.json`` exists). Its messages go to ``cache_dir/f5_worker.log`` (a full pipe would stall it)."""
        before, total = self._progress_base if self._progress_base[1] else (0, len(items))
        log_path = cache_dir / "f5_worker.log"
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            job, out = Path(tmp) / "job.json", Path(tmp) / "results.json"
            job.write_text(json.dumps({"model": self.repo, "nfe": self.nfe, "attempts": self.attempts,
                                       "device": self.device, "prefix": self.prefix, "slack_s": self.slack_s,
                                       "retry_lost_words": self.retry_lost_words, "compile": self.compile,
                                       "audio_check": self.audio_check, "rescue": self.rescue,
                                       "rescue_fallback": self.rescue_fallback,
                                       **({"rescue_fallback_attempts": self.rescue_fallback_attempts}
                                          if self.rescue_fallback else {}),
                                       **({"rescue_fallback_model": self.rescue_fallback_model}
                                          if self.rescue_fallback and self.rescue_fallback_model else {}),
                                       **({"rescue_fallback_checkpoint": self.rescue_fallback_checkpoint}
                                          if self.rescue_fallback and self.rescue_fallback_checkpoint else {}),
                                       **({"rescue_fallback_vocab": self.rescue_fallback_vocab}
                                          if self.rescue_fallback and self.rescue_fallback_vocab else {}),
                                       "trim": self.trim,
                                       "items": items,
                                       "stats_path": str(cache_dir / "f5_timing.json")},
                                      ensure_ascii=False), encoding="utf-8")
            done_keys: set[str] = set()

            def report_progress() -> None:
                for item in items:
                    key = item["key"]
                    if key in done_keys:
                        continue
                    take = cache_dir / f"{key}.take.json"
                    if not take.exists():
                        continue
                    if not self.rescue_fallback:
                        done_keys.add(key)
                        continue
                    try:
                        meta = json.loads(take.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if isinstance(meta, dict) and not meta.get("fallback_pending"):
                        done_keys.add(key)
                progress.tick(before + len(done_keys), total, "lines")

            run_worker(ENV_WORKERS["f5"], [str(job), str(out)], log_path, python=self.python,
                       cwd=REPO_ROOT, on_poll=report_progress, poll_s=WORKER_POLL_S)
            results = {r["key"]: r for r in json.loads(out.read_text(encoding="utf-8"))}
        for item in items:
            item["result"] = results.get(item["key"])
        progress.tick(before + len(items), total, "lines")
