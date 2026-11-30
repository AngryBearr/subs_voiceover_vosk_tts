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
`false`), completed **M3** (46-line flagged rescue benchmark, post-processed stress check, TeraTTS clipping
guard, 30.11 blind listening: `espeech_rescue_smart` beat production 82% vs 47% (13W/4T/1L) on flagged lines
and took #1 at 90% on stress/controls, `Qwen3-TTS` dropped at 62%, `voiceover.engines.f5.rescue: true` enabled
by default, plus `обо`/`кое-` unstressed fix in `fill_dictionary_stress`), and completed **M4** (time-only
`start`/`end` edits preserving verified WAVs with zero TTS calls, instant per-line playback and subprocess
preview in `ui/line_preview.py`, and the 6-episode neighbor-pause scheduling audit keeping
`voiceover/timeline.py` unchanged) are in `docs/history.md` and `docs/experiments.md`.

### M5: generic voices, permanent identities and multiple shows — next

- Use permanent `person_id`, not string names, as identity; reduce the remaining generic voices
  with Survivor `voice_bank.identities` / `stitch` (the user's existing priority, detailed below).
- Done 30.11 (M5A): tribe and group names such as Kalo are never people (`nonpersons`, on). Open (M5B):
  the short-line subtitle repair (`subtitles.short_hint_repair`) is opt-in; S51 +3/905 and held-out S48
  +2/2417 with no losses, S20 `>>` F1 unchanged; promote after a listening check.
- Done 1.12 (M5B): permanent `person_id` in the voice bank (v1 read as is; S51 copy: 22/22 references resolve as
  before). Done 1.12 (M5C): show profiles (`stt/shows.py`, `shows.<key>.settings.show`: subtitles-first,
  `source_lang`, `cast_scope`, `merge_identities`, non-speech kept, OP/ED skipped, cast / card kind, core roles), the
  `anime` profile, TAR team cards and cast prompt, own voices before stand-ins. Open: a real TAR replay (the TAR folder
  is empty) and a first anime episode; then promote identities / stitch for Survivor after the S51 hidden-label check.

## Remaining generic voices (the user's existing priority; M5)

After own-voice clones, `fill.voice: speaker` and `season_voices.guests: home` (all on by default since 21.11,
`docs/history.md`, study of 20.11), what is left per season: mixed clusters (S20 34, S49 65, S50 36 lines),
speakers under 1 s of clean speech (1-22 lines), fill lines whose speaker has no voice (1-21), speakers of
unknown gender (S50 84: the tribe "Kalo" named as a person). Planned:

- (a) voice identities across episodes for Survivor (`voice_bank.identities` / `stitch`, today on only for
  The Amazing Race), so a small unnamed voice gathers speech from several episodes and a mixed cluster splits
  into its voices; measured on S51 (SDH labels) before any default;
- (b) a tribe name is never a speaker name ("Kalo") — done 30.11 (`nonpersons`);
- (c) subtitle labels as hints where they exist.

## Listening and reference follow-ups

- Optional follow-up after M3: `Misha24-10/F5-TTS_RUSSIAN` v2 (CC-BY-NC-4.0, 86% on flagged lines / 87% on
  stress in the 30.11 blind pack) as an opt-in second-stage fallback only for the rare lines that stay flagged
  after ESpeech's rescue ladder; optional ear check for M2C reference candidates
  (`output/exp_m2_20261129/ref_selection/`: Russell, Parvati, Richard Hatch, Brady, Ana, Alexis).
- Voiced seasons awaiting listening (see the run-state notes): S51 re-voiced 23.11, S48, S01E01, S20 rebuild.

## Other shows: The Amazing Race (M5)

Code done 1.12 (M5C, `docs/history.md`): the team-card parser, the generic cast prompt (`cast_kind: teams`), the
own-voice fallback before stand-ins. Not done: a real replay and a whole season — `/media/angrybear/new_large_storage/
The Amazing Race` is empty; copy the episodes there, run `stt.run --prepare` on S01, check the team-card hints in
`speakers.json` and the own-voice share, then listen.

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
