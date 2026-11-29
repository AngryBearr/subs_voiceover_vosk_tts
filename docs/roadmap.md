# Roadmap

Open items only. The full chronological log of finished studies, plans and stages (with every number, date
and verdict) is `docs/history.md`; measurements are in `docs/experiments.md`; how the pipeline works today is
`docs/stt_local.md`. Superseded plans live in `docs/archive/`.

## Approved milestones (29.11.2026)

Blind Step 1-2 results and completed quick wins are in `docs/history.md` (24-29.11 entries).
M1 is in progress: the read-only timing/speech-check audit is done; the guards below are not
implemented yet. M2-M5 are approved follow-ups, not claims of completed work or changed defaults.

### M1: quality guards and diagnostics — in progress

- Read-only timing/speech-check audit done: `output/exp_m1_20261129/audit_speech_check_and_timings.{md,json}`.
- Implemented on M1 branch (pending final M1C merge & release to `develop`): `voiceover/audio_quality.py`
  (`tail_noise`, `clicks_pops`, `clipping`, `silent_or_corrupt` soft retry guard in `voiceover/f5_worker.py`
  and `stt/ru_samples.py`) and `truncated_end` detection in `voiceover/speech_check.py`.
- In progress: evaluate U³-xi-style quality-weighted ResNet293-ft speaker centroids on S20/S51 before any default.

### M2: reference selection, dynamics, `reduce_silence` and speed

- Fix `utils/reduce_silence.py` hard zero-splices: M1B calibration (`output/exp_m1_20261129/audio_quality_calibration.md`)
  found that 4 of 5 audible clipped-word/click defects in the 25.11 blind set sat directly on
  `reduce_silence` zero-insertions (no fade, cutting quiet final consonants). Keep 0.1-0.15 s of natural
  pause tail with short crossfade/ramps and verify by blind listening (affects all three TTS engines).
- Prefer calm non-Reunion references when suitable, retaining the Hatch/Russell/Parvati caveats
  from the blind test. Rank prosody, tempo and loudness against the original (the Selectel
  author's approach), together with UTMOSv2/DNSMOS quality in `stt/voice_bank.py` and `stt/ru_samples.py`.
- Transfer the original speech's loudness envelope to the dub rather than making every line equally loud.
- Verify `voiceover.engines.f5.compile: true` on a full episode, including dynamic lengths,
  recompilation/startup cost and quality, before recommending it.
- The user explicitly requested a future F5-TTS TensorRT-LLM runtime evaluation after the real
  timing audit. Compare against measured whole-stage time, including checks and retries, not
  model-only throughput; no runtime replacement has been selected.

### M3: rescue the roughly 3% of ESpeech lines still flagged

The current six-episode audit has 3.02% pronunciation flags, not 3.02% human-confirmed failures.
Benchmark additional retries/seeds/parameters against `siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf`,
`Misha24-10/F5-TTS_RUSSIAN` and `Andreevai/f5-tts-russian-emotional`. Compare clean TeraTTS/Vosk
fallback speech with voice swapping against pure ESpeech retries; do not replace the winning
main engine without listening evidence.

### M4: editing UX and timing

Use OpenDub/VideoLingo interaction patterns where useful: preserve WAVs for time-only edits;
instant per-line playback without rebuilding the dub; verify existing scheduling and add borrowing
of empty neighbouring pauses before speedup where it is missing.

### M5: generic voices, permanent identities and multiple shows

- Use permanent `person_id`, not string names, as identity; reduce the remaining generic voices
  with Survivor `voice_bank.identities` / `stitch` (the user's existing priority, detailed below).
- Never accept tribe names such as Kalo as people; use subtitle hints and context for emotional
  speaker flips on lines shorter than 1.5 s.
- Isolate Survivor assumptions into show profiles: subtitles-first, `source_lang`,
  `cast_scope: "show"`; no automatic identity merging for anime; preserve laughter/applause,
  support OP/ED skipping, and carry the work through to The Amazing Race.

## Remaining generic voices (the user's existing priority; M5)

After own-voice clones, `fill.voice: speaker` and `season_voices.guests: home` (all on by default since 21.11,
`docs/history.md`, study of 20.11), what is left per season: mixed clusters (S20 34, S49 65, S50 36 lines),
speakers under 1 s of clean speech (1-22 lines), fill lines whose speaker has no voice (1-21), speakers of
unknown gender (S50 84: the tribe "Kalo" named as a person). Planned:

- (a) voice identities across episodes for Survivor (`voice_bank.identities` / `stitch`, today on only for
  The Amazing Race), so a small unnamed voice gathers speech from several episodes and a mixed cluster splits
  into its voices; measured on S51 (SDH labels) before any default;
- (b) a tribe name is never a speaker name ("Kalo");
- (c) subtitle labels as hints where they exist.

## Listening and reference follow-ups

- Russian clone samples: the Selectel author's taste ranking (melody, loudness, tempo against the original) is
  still open in M2 (`docs/history.md`, experiment of 19.11).
- Voiced seasons awaiting listening (see the run-state notes): S51 re-voiced 23.11, S48, S01E01, S20 rebuild.

## Other shows: The Amazing Race (M5)

Not done (`docs/history.md`, proposal of 10.11 and trial of 8.11): the card parser for team cards, the generic
cast prompt (step 4), the self-clone fallback, a whole season.

## Smaller open items

- Shouts: an OpenRouter speech-to-text backend in `stt.asr` (MAI-Transcribe-2, Scribe v2) for the fill /
  fusion, if the user wants it (`docs/history.md`, plan of 10.11).
- Re-grouping the turns with a bonus for DiariZen's clusters (B-cubed on S51 0.569 -> 0.613, not run through
  the pipeline); remaining stress errors of other kinds (`docs/history.md`, plan of 1.11).
- Old-season speakers: the card persons as extra Viterbi states (about one point; `docs/history.md`, plan of
  31.10); a LavaSR fine-tune for narrowband seasons (plan of 7.11).
- S20E02 / E03 in cloned voices: re-voice with `--engine f5` so Courtney and Danielle get their clips.
- Tips from Telegram and 4pda still untested: `docs/history.md` §6.

## Not planned

- MOSS-Transcribe-Diarize as a third ASR fusion input (not better than Cohere + Whisper: 9.6% vs 9.1% WER).
- Nemotron-3-Diarization: at most 8 speakers; episodes have 16-21.
