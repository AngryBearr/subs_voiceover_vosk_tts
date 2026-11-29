# Roadmap

Open items only. The full chronological log of finished studies, plans and stages (with every number, date
and verdict) is `docs/history.md`; measurements are in `docs/experiments.md`; how the pipeline works today is
`docs/stt_local.md`. Superseded plans live in `docs/archive/`.

## Approved milestones (29.11.2026)

Blind Step 1-2 results, quick wins, completed **M1** (audit, `voiceover/audio_quality.py`, `truncated_end`,
soft retry guard, rejected U³-xi check) and completed **M2** (smooth `reduce_silence` splices, opt-in
`mix.match_dynamics`, calm non-Reunion + Selectel speech-manner reference ranking in `stt/ref_quality.py`,
and full-episode `torch.compile` + TensorRT-LLM evaluation) are in `docs/history.md` and `docs/experiments.md`.
M2 blind listening (`STT_listen_2026-11-29_m2/`: `01_reduce_silence`, `02_loudness_dynamics`, `03_f5_compile`)
is pending before flipping `mix.match_dynamics` or adding large-batch-only `compile`. M3-M5 below are open.

### M3: rescue the roughly 3% of ESpeech lines still flagged — next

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

- M2 blind pack awaiting listening (`STT_listen_2026-11-29_m2/`: `01_reduce_silence`, `02_loudness_dynamics`,
  `03_f5_compile`) before flipping `mix.match_dynamics` or adding large-batch-only `compile`; optional ear check
  for M2C reference candidates (`output/exp_m2_20261129/ref_selection/`: Russell, Parvati, Richard Hatch, Brady,
  Ana, Alexis).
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
