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

### M5: generic voices, permanent identities and multiple shows — done (01.12.2026)

- Completed M5A (`nonpersons` tribe/group guard, opt-in `subtitles.short_hint_repair`), M5B (permanent `person_id`
  with v1 dual-read), M5C (show profiles `amazing race` / `anime`, TAR team cards, generic cast prompts, `source_lang`,
  `subtitles_first`, `preserve_non_speech`, `skip_op_ed`, own voices before stand-ins), plus the 01.12 live runs on
  TAR `S01E01` and Death Note Ep 01 (v1 → v2) with music/hallucination filtering (also on Survivor via reference
  Whisper scores), speech-onset alignment, CJK joining, and speaker/gender stability guards (`docs/history.md`).
- Remaining small M5 follow-ups folded into M6 below: promoting `subtitles.short_hint_repair: true` after listening
  and multi-episode TAR S01 validation.

---

## Milestone 6 (Next): Acoustic Hygiene, Clean Multi-Episode Voice Selection & Speaker/Gender Robustness

Driven by the 01.12 live listening on Death Note v2 and TAR S01E01. Goal: **clean, natural, consistent character
voices across reality TV, anime, and movies** — never cloning a character from a radio/TV/echoey/shouting clip
(e.g. Light's mother in Death Note v2 inheriting a narrowband TV news clip from mixed cluster `S06`) and keeping
speaker identity and gender stable through loudspeakers, crying, shouting, and voice imitations.

### M6A — Acoustic Sound Classification & Speech vs Music/SFX Separation

- **Problem:** Heuristic word-density + Whisper-score filtering catches OP/ED hallucinations and silence ghosts, but
  still relies on ASR output and cannot cleanly classify singing vs speech with music, laughter, crying, screaming, or
  radio/telephone/PA effects across arbitrary shows, anime, and movies.
- **Plan:**
  1. Benchmark a lightweight acoustic event / audio-tagging or speech-vs-music classifier (e.g. YAMNet / PANNs /
     inaSpeechSegmenter / Silero-music or Demucs vocals-vs-accompaniment ratio) on real clips from Survivor (`S51`),
     TAR (`S01E01`), and Death Note (OP/ED, background BGM dialogue, loudspeakers, alley screams).
  2. Tag segments/frames with acoustic context (`clean_speech`, `speech_over_music`, `singing_only`, `band_limited_radio`,
     `reverb_echo`, `scream_cry`) before ASR/diarization/reference-picking so:
     - pure singing / music stretches never produce subtitles or voice-over (even without subtitles or chapters);
     - `band_limited_radio` / `reverb_echo` / `scream_cry` clips are flagged so reference selection avoids them and
       speaker/gender stages know the voice is acoustically distorted.

### M6B — Clean Reference Selection, Anti-Radio/Anti-Echo Scoring & Multi-Episode Character Averaging

- **Problem:** Today `voice_bank --export` and `own_voice` pick reference clips mostly by duration, speaker cosine,
  and basic `music_db`/`calmness`. They do **not** reject narrowband TV/radio/PA audio, heavy room reverb/echo, or
  mixed clusters (like `S06` in Death Note v2 merging a TV anchor and Light's mother → Light's mother sounded like a
  radio broadcast). On single episodes of high-cast shows (TAR S01E01: 23 speakers), many people lack one long clean
  solo stretch and fall back to noisy `own_voice` or generic stand-ins.
- **Plan:**
  1. **Acoustic cleanliness metrics in `stt/ref_quality.py`:** add objective, fast CPU/GPU quality features per
     candidate utterance:
     - **Bandwidth / radio-effect detector:** high-frequency roll-off ratio (energy in 4–8 kHz vs 0.3–3.4 kHz) and
       low-frequency cut (<250 Hz) to detect telephone/TV/loudspeaker speech and heavily penalize or disqualify it as a
       cloning reference when full-band speech exists.
     - **Reverb / echo & neural speech quality:** dereverb / C50 clarity proxy and/or neural MOS (UTMOS / DNSMOS /
       NISQA) + SNR after Demucs vocal separation, scoring every utterance of a person by cleanliness, steadiness, and
       lack of echo/artifacts.
  2. **All-utterances multi-episode character voice pool (shows, anime, movies):**
     - Support scanning **N episodes (or a whole movie / arc)** to gather *all* utterances of each `person_id`
       (respecting `merge_identities: false` for anime by matching on resolved character name/`person_id`, not raw
       voice actor similarity across characters).
     - **Acoustic outlier rejection & centroid averaging:** compute each character's clean acoustic centroid (excluding
       narrowband/TV/echo/screaming outliers!), drop foreign-voice intrusions inside a cluster (splitting mixed
       clusters like TV anchor vs Light's mother by combining speaker embedding + acoustic environment + gender!), and
       rank candidate clips by `(closeness to clean centroid, bandwidth fullness, low reverb/MOS, calm manner)`.
     - **Best-of-N clean reference synthesis:** build the cloning reference either from the single cleanest full-band
       utterance or from a smooth stitched composite of the top 2–3 cleanest calm utterances across episodes, then
       generate multi-take X-Voice `ru_samples` scored against the character's **averaged clean centroid** (not one
       noisy clip!).
  3. **Verify on real data + blind listening:** test on Death Note (re-checking Light's mother vs TV newsreader),
     TAR `S01E01-E05` (multi-episode run replacing short `own_voice` and `standin_pool`), and Survivor `S51`/`S48`.

### M6C — Speaker & Gender Robustness on Distorted Speech (Loudspeakers, Crying, Voice Imitation)

- **Problem:** Remaining `review.json` errors come from (a) diarization merging opposite-gender voices during screams
  or quiet off-screen lines (Death Note alley screams, brief female lines in male clusters), and (b) gender models
  misfiring on band-limited loudspeakers, crying, or men imitating women.
- **Plan:**
  1. **Acoustic-aware gender & cluster splitting:** split clusters that contain two distinct high-confidence gender
     or acoustic-environment sub-clusters (e.g. narrowband TV anchor vs full-band home voice in `S06`; screaming victim
     vs biker in `S01`), before naming and `own_voice` extraction.
  2. **Distorted-speech robustness for gender classification:** test data-augmented fine-tuning or calibration of the
     gender classifier (`stt/line_gender.py`) with bandpass (300–3400 Hz), reverb, and pitch/emotion variations, plus
     stronger scene-continuity / character-identity priors so a known character never flips gender when crying or
     imitating another voice.
  3. **Multi-episode TAR S01 benchmark (`E01-E05`):** run 3–5 episodes of `/media/angrybear/large_storage/Downloads/The Amazing Race Season 1 - 30/Season 01` together with the new guards and M6B clean reference selection to verify dramatic reduction in `standin_pool` usage and gender errors.

## Remaining generic voices (tracked under M6B/M6C)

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

## Other shows: The Amazing Race (follow-up under M6C)

Code done 01.12 (M5C, `docs/history.md`) and single-episode live replay done on `S01E01` (`output/stt_demo_m5/`):
team-card parser, `cast_kind: teams`, 93/94 Stremio SDH labels pinned, 93.3% cloned lines. Next (under M6C):
run 3–5 episodes of `/media/angrybear/large_storage/Downloads/The Amazing Race Season 1 - 30/Season 01` together
so `voice_bank` and `season_voices` gather clean multi-episode clips instead of short `own_voice` / `standin_pool`
fallbacks.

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
