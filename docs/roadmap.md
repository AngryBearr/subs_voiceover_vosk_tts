# Roadmap

Open items only. The full chronological log of finished studies, plans and stages (with every number, date
and verdict) is `docs/history.md`; measurements are in `docs/experiments.md`; how the pipeline works today is
`docs/stt_local.md`. Superseded plans live in `docs/archive/`.

## Approved milestones (29.11.2026)

Blind Step 1-2 results, quick wins, completed **M1** (audit, `voiceover/audio_quality.py`, `truncated_end`,
soft retry guard, rejected U³-xi check), completed **M2** (smooth `reduce_silence` splices, opt-in
`mix.match_dynamics`, calm non-Reunion + Selectel speech-manner reference ranking in `stt/ref_quality.py`,
full-episode `torch.compile` + TensorRT-LLM evaluation, and the blind listening of 29.11: the new splice won
12 of 12, dynamics tied 8 of 8 so `match_dynamics` stays `false`, compile vs eager tied so `compile` stays
`false`) and the **M3** benchmark and fixes (below) are in `docs/history.md` and `docs/experiments.md`.

### M3: rescue the roughly 3% of ESpeech lines still flagged — benchmark and fixes done, awaiting listening

Done on 29.11: 46-line benchmark (ESpeech retries and rescue ladder 31/40 strict-clean vs 24/40 for production's
3 attempts; Misha v2 29/40; Andreevai = a copy of Misha v2; Qwen3-TTS 34/40 with a weaker voice match and
9.38 s/line; OpenVoiceV2 blocked), stress checked on the post-processed take, the optional F5 rescue ladder
(`voiceover.engines.f5.rescue`, off) and the TeraTTS clipping guard. Open: the user's blind listening of
`/media/angrybear/new_large_storage/Survivor/STT_listen_2026-11-29_m3/` (28 groups) decides whether to turn
`rescue: true` on and whether Qwen3-TTS or Misha become an external fallback for lines ESpeech cannot pass;
do not replace the main engine without listening evidence.

### M4: editing UX and timing — next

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
