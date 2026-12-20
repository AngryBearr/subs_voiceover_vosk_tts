# Roadmap

Open items only. The full chronological log of finished studies, plans and stages (with every number, date
and verdict) is `docs/history.md`; measurements are in `docs/experiments.md`; how the pipeline works today is
`docs/stt_local.md`. Superseded plans live in `docs/archive/`.

## Original-audio emotion detection — Waves 1–11 completed (21.12.2026)

Completed source-emotion detection and Track 11 integration (`stt.emotions`, `emo_det_env`,
`emotions.json`). The supplied evaluation reports **89.3% combined precision on 12 unseen episodes**
and **100% deterministic** results on the tested inputs; these are research measurements, not a new
integration GPU run. `stt-emotions-v1` is ready for emotional TTS. The integration detects only:
production synthesis stays calm, existing dubbed archives and the nine main stage marks stay intact.
Details, opt-outs and the API are in `docs/stt_local.md`; the completed milestone is in `docs/history.md`.
Emotional synthesis remains a separate future task subject to the M8 reopening criteria below.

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
- The two small M5 follow-ups were closed in M6: the multi-episode TAR S01 validation is done, and
  `subtitles.short_hint_repair` stays opt-in (`false`) — it repaired nothing on unseen TAR `S01E02–E05`.

### M6: acoustic hygiene, clean voice selection & speaker/gender robustness — done (02–07.12.2026)

Code merged to `develop @ b089120` on 02.12; the multi-episode TAR benchmark closed it on 07.12. Details and every
number in `docs/history.md`.

- **M6A:** `stt/acoustic.py` tags each stretch relative to its own track (narrowband/radio, reverb/echo, scream/cry,
  singing, speech over music), plus an optional AST audio tagger (`acoustic.enabled: true` by default,
  `acoustic.audio_tagger: true` for `anime`).
- **M6B:** a clean cloning centroid and anti-radio / anti-echo reference scoring (`stt/ref_quality.py`), acoustic
  hygiene in `stt/voice_bank.py` and `stt/own_voice.py`, a multi-episode `ref_pool` and clean-centroid scoring in
  `stt/ru_samples.py`.
- **M6C:** in-band `stt/cluster_split.py`, `mixed_with`, `dissolve_reject`, distorted-speech gender guards in
  `stt/line_gender.py`, `review.json` hints, prints/voice on the refined diarization; `speaker_refine.regroup_turns`
  stays opt-in (off by default after it hurt anime).
- **Multi-episode check (TAR `S01E02–E05` seeded from E01, `$0`):** `0 / 3,317 (0.0%)` TeraTTS, `90.6%` of lines from
  the season bank, `97.3%` real voices (`98.7%` on `E03–E05`), gender mismatch `0.5%` at `0.90`, one likely false
  gender flip in all 3,317 lines.
- **M6C follow-up (08.12.2026):** false per-line gender flips on shouts / voice imitations of a speaker's own voice
  are now guarded at the source by `line_gender.own_voice_guard` (`stt/line_gender.py`, `docs/history.md`). Fine-tuning
  the gender classifier itself remains deferred unless new false flips surface.

### M7: «Zero-TeraTTS» — done (06.12.2026)

Branch `feat/zero-teratts-wave-1` (from `origin/develop @ b089120`); details and every number in `docs/history.md`.

- **Result:** on the 5 core episodes (2,988 voiced lines: Death Note E01+E02, TAR S01E01, Survivor S20E02, S50E02)
  the `f5` track went from `212/2988 (7.1%)` TeraTTS lines and `8/8` TeraTTS crowd lines to **`0 (0.0%)` TeraTTS**,
  `94.58%` real voices (`2415 bank`, `367 own`, `43 subcluster`, `1 reassign`, `162 donor_twin`).
- **What was built:** `voice_assignment` provenance and `stt/voice_audit.py` (Wave 0); 62 studio Russian donors
  (31M / 31F) in `models/espeech_donors` matched by Voice Twin v2, native ESpeech crowd (Wave 1 v2, blind A/B
  speech `79% vs 0%`, crowd `58% vs 17%`); per-cue split of mixed clusters (`stt/voice_split.py`, Wave 2);
  conservative `gender_by_voice` resolver (`stt/gender_resolve.py`, Wave 3); `own_voice.min_s = 1.0` confirmed, hard
  quality floor (`MIN_SIMILARITY = 0.35`, `HARD_MAX_CER = 0.15`), batched Demucs vocal recovery and cross-episode
  `ref_pool` for unnamed recurring identities (Wave 4; Wave 3 + 4 blind A/B `2.00/2.00`, `Чисто 12/12 vs 5/12`).
- **Defaults since Wave 5:** `voiceover.engines.f5.fallback: "donor"`, `own_voice.split_mixed: true`,
  `resolve_gender_by_voice: true`, `crowd.f5_native: true`, `own_voice.demucs_recovery: true`,
  `min_similarity: 0.35`, and universal SDH non-speech suppression (`preserve_non_speech: true` across all shows,
  skipping sound descriptions from translation/TTS/crowd and stripping inline tags, `e903d09`); the pre-M7
  behaviour is pinned in `presets.previous`. Per-show preflight donor-library guard, `stt.selftest` donor check,
  movie `standins.json` isolation, `CaseAwareRUAccent` (40/42 capitalized-homograph stress errors fixed,
  `prepare_version` `3 -> 4`).
- **Live check on unseen media with the defaults (`$0`):** TAR `S01E02` seeded with the E01 season bank —
  `0/869` TeraTTS, `93.7%` real voices, gender mismatch `0.5%` (approved by ear); `Superman: Doomsday` (77.7 min,
  `--show movie --engine f5`, rebuilt after SDH fix) — `0/670` TeraTTS, `131` SDH cues skipped (`0` bracketed RU
  lines left), `90.6%` real voices with `voice_bank.enabled: false`, cos median `0.647`, p10 `0.173`.
- **Skipped on data:** the pre-translate structural `cluster_split` (0 first-person translation gender errors in
  all 2,988 lines; the remaining 162 donor lines are `<1 s` tails and cameos).

### M8: emotional character voiceover — CLOSED (NO-SHIP) after Waves `0A–0M`; production stays on `M7_calm` (11.12.2026)

Full measurements, failure modes, and all blind-listening verdicts are recorded in `docs/experiments.md` (section
"Emotional character voiceover (M8 Wave 0A–0M, 07–11.12.2026)") and `docs/history.md`. Research harnesses are archived
in `research/exp_m8_w0*.py` and `research/w0*_worker.py` (zero production code modified; raw `output/exp_m8_w0/` artifacts
were deleted 11.12.2026 after closeout).

- **Summary verdict (Waves 0A–0E, 07–08.12.2026):**
  - **0A (`RU studio -> ESpeech`)**: ESpeech transfers `60.9%` arousal cleanly (`0.000` CER, `0%` stress errors), but
    foreign donor timbre failed continuity (`continuity_delta -0.167`).
  - **0B (`real EN screams -> X-Voice cfg=3.2 -> ESpeech`)**: rejected by ear (`+13..+15 st` octave distortion);
    `D_best_take` (calm ref, 4 seeds) kept only `8%` arousal.
  - **0C–0D (18-scene video-synced blind listening, `output/exp_m8_w0/w0d_blind/blind_pack/results_decoded.md`)**:
    `Fish_bypass_ESpeech` **81%** (`4W/7T/5L` vs M7), current prod **`M7_calm` 81%** (`15/18` «Попал в эмоцию»),
    `Fish_direct_RU` **69%** (`#1` on `whisper` 92%), 3-hop `IndexTTS_vec` **69%** (muffled/echo/robotic).
  - **0E (`Step-Audio-EditX`)**: **hard NO-GO** for Russian (`CER 0.20–0.44`).
- **Wave 0F–0H verdicts (10.12.2026, `docs/m8_emotions_wave0fg_plan.md`):**
  - **0F (whisper suite, `output/exp_m8_w0/w0f_whisper/blind_pack/results_decoded.md`, 6/6 rated):**
    - **`0F-1` (Dialogs studio whisper -> ESpeech, `0` new weights): #1 by ear (`92%` on whisper, `4W/0T/0L` vs `M7_calm`, `6/6` «Настоящий шёпот»)** — donor timbre shift (`cos_hero ≈ 0`) rated acceptable; also whispered on the 2 neutral controls; fixed `-40 dBFS` trim clipped «Как стыдно» on `g15` (proposed `-55 dBFS` threshold tested only in 0H harness, not changed in production).
    - **`0F-3` (Fish + `atempo`): #2 (`85%` whisper, `4W/0T/0L` vs `M7_calm`)** — cleaner voice, softer whisper, heavy 4B model footprint.
    - **`0F-2` (WORLD vocoder `tilt_high`): HARD REJECT (`0%`, `0W/0T/6L` + `0W/0T/3L` in 0G = 9/9 «робот»)** despite passing objective checks (partly by construction; `g15` `1.60/1.58 s` cleared `0.3 s` allowance).
  - **0G (Seed-VC reference factory, `output/exp_m8_w0/w0g_ref_factory/blind_pack/results_decoded.md`, 11/11 rated):**
    - **`seedvc_v1` vs `M7_calm`: NO-GO by ear (`0W/8T/0L`, `88%` vs `88%` on the 8 shared scenes; `M7_calm` `91%` overall includes 3 WORLD-only whisper scenes)** — hero voice preserved well, but Seed-VC flattened emotion to **3 vs 3** parity on «Попал в эмоцию» (`angry` 1 vs 2, `sad` 2 vs 1; `neutral` Rick `g09` added distortion) and re-voiced `whisper` donors (`0.00–0.15 -> 0.25–0.41`). Temporary folders `tmp_seedvc` (`9.5 GB`) and `tmp_world_env` (`74 MB`) deleted after user approval.
  - **0H (`EmoSteer-TTS` activation steering inside ESpeech DiT, `arXiv:2508.03543`, `output/exp_m8_w0/w0h_steer/report_0h.md`, `0` new weights, `14m 57s` wall time / ~11 min GPU synthesis; run at user request to complete Phase 3):**
    - **Pre-registered objective gate: NO-GO** (no `blind_pack` built automatically). `s_hat` outscored `v_mean` on all 3 emotions (`s_hat` clean vs `v_mean` dirty on `angry`/`whisper`, reversed on `sad`; `whisper` mix used 13 tokens).
    - **`angry` / `sad`:** `angry` at `a=0.5` was weak (`28%`, `GigaAM Δ 0.000`) and at `a=1.0` hit `42%` audeering transfer coinciding with lower `voiced 0.56 -> 0.27`, `RMS -23.9 -> -31.2 dBFS`, `cos_hero 0.407`, `cont -0.084`, and `g06` collapsing to raw silence (`-87 dBFS`); `sad` dropped arousal smoothly (`0.687 -> 0.330`) with identity drift (`cos_hero 0.388 -> 0.170`).
    - **`whisper a=0.5` near-miss:** missed ONLY `continuity >= -0.050` by `0.001` (`-0.051`) on untouched hero `calm_ru_wav`, passing median `cos_hero 0.468` (Rick `0.352`, Genevieve `0.353`), `cos_M7 0.766`, `voiced 0.18 vs 0.56`, `RMS -30.7 vs -23.9 dBFS`, `CER 0.000`, `0/4` stress errors, `0` defects, `0` overflows (no matched fixed-seed `α=0` control).
  - **Wave 0I–0J blind verdicts & 3-subagent audit (11.12.2026):**
    - **0I blind (8/8):** `M7_calm` `100%`, **`FE_calm` `67%`** (`0/8` defects, emotion/pauses praised on 6/8, lost on donor F0 shift `-6..+5 st` & missing late hero polish), `SKETCH` `33%` (`3/8` defects, cross-speaker DTW drift), `INV_4c` `0%` (`8/8` flanger dead end); audit also caught energetic donor applied even on sad/neutral lines.
    - **0J blind (8/8):** `M7_calm` `100%`, **`Z3_patch` `53%`** (`0/5` defects, tied #1 `4/4` on `g01` where right edge hit `-74 dB` silence, seams/F0 cliff on 4/5 mid-word splices), `Z3_direct` `27%` (foreign accent + `4/4` homographs, tied #1 on `g06` sad), `Z3_ESpeech_emo` `25%` (`5/5` angry/excited falsetto defect from stacked collinear controls vs **tied #1 `3/3` on `g06` sad**).
  - **Wave 0K — fixed rematch & hybrid showdown (`6m 27s` wall time; blind 8/8 decoded 11.12.2026):**
    - Fixed audited 0I/0J issues (`0` automatic defect flags, `0` overflows, `0/4` homographs across all 4 arms; neutral `g18` explicit passthrough on `K1–K3`, processed on `K4`): **`K1` (`Z3_ESpeech_v2`)** (`speaker_cfg_scale=1.35`, single-axis + shortened `steer_release`, `-23 LUFS`, strict `F0<=+4 st` & `cos>=0.40` gate), **`K2` (`K2a_FE_psola`)** (PSOLA pitch-matched donor + `t_start=0.05` + `t_stop=0.85` hero ODE + `n_avg=2` + sad donor), **`K3` (`K3a_ESpeech_inpaint`)** (native F5 `edit_mask` on `5/5` silence-bounded spans, single Vocos decode), **`K4` (`M7_pause_dyn`)** (natural pauses + original loudness contour).
    - **Blind verdict (8/8): NO-GO for shipping** — **`M7_calm` 92%** (`8/8` #1), **`K3` 87%** (`5/5` ties; seams gone, but barely distinguishable from `M7_calm` on `4/5` scenes), **`K4` 83%** (`6/8` ties; pauses didn't change delivery), **`K1` 65%** (`0/4` #1; falsetto fixed vs 0J `25%`, still too flat or off-voice on angry `g07`), **`K2` 57%** (`1/7` #1; tone artifacts / dropped word on `g02`/`g07`/`g08`).
  - **Closed verdict on synthetic / zero-shot emotions (Waves `0A–0K`):** fabricating emotions out of a single flat calm clone (`X-Voice`, `IndexTTS`, `Fish`, `Step-Audio-EditX`, `WORLD`, `Seed-VC`, `EmoSteer-TTS`, `FlowEdit`/`SKETCH`/`INV_4c`, `ZONOS3-Mini` factory/direct/patch, `ESpeech edit_mask`) is **closed** — do not repeat these approaches unless a new native Russian expressive TTS model appears (with `+` stress control, `fix_duration`, and disentangled emotion/identity). Production stays on `M7_calm`.

- **Real multi-mood emotion banks — tested in 0L/0M (11.12.2026), closed:**
  - **0L (`Actor_multimood`, `research/exp_m8_w0l_multimood.py`):** `Dialogs` actors `D`/`M`/`S` (`11` curated mood clips) through untouched production `ESpeech` (`prod_retry`, soft `-55 dBFS` whisper trim). Automatic: `CER 0.000` on `10/10` scenes, `0/4` homographs, `GigaAM angry 0.96`, real whispers (`voiced 0.22` / `0.11`), but foreign voice (`cos_hero 0.33`). **Blind 10/10: `Actor_multimood` 89%** (`9/9` #1 incl. 2 all-way ties; `5W/4T/0L` vs `M7_calm`, `7W/2T/0L` vs `Actor_calm`), `M7_calm` 55%, `Actor_calm` 55%; «Попал в эмоцию» `3`, «Чужой голос» `5`, `0` defect tags. `ESpeech` can act and the `-12 dB` mix does not hide it — the blocker is the unpaired hero timbre.
  - **0M (final-take VC, `research/exp_m8_w0m_final_vc.py`):** finished `Actor_multimood` takes converted into each hero's `calm_ru_wav`. **`VC_SeedF0`** (Seed-VC `44.1 kHz` F0 DiT, per-hero shift Perry `-4`, Leslie `-2`, Genevieve `-6`, Rick `+4`) passed all `15/15` gates (`cos_hero 0.80` angry, `f0_corr 0.943`, `GigaAM angry 0.981`, `0` defects); `VC_SeedV1` and `VC_OpenVoice` failed (F0 corr / Rick identity, `g15` whisper); on neutral control `g18`, every VC arm dropped «Оззи» (`CER 0.036–0.073`). **Blind 9/9:** `M7_calm` 83%, `Actor_multimood` 83% (`3W/3T/3L`; `3/3` notes: voice not like the original), `VC_SeedV1` 72% (`2W/4T/3L`), `VC_SeedF0` 64% (`1W/1T/7L`), `VC_OpenVoice` 56% (`1W/2T/6L`).
- **Final M8 decision (11.12.2026): NO-SHIP, closed for the current TTS/VC generation.** Production keeps untouched `M7_calm` for all heroes. Unconverted studio acting broke hero voice continuity in listening (only 3 multi-mood Russian speakers `D`/`M`/`S` were available in the tested `Dialogs` corpus); zero-shot VC restored identity on objective metrics, yet every VC arm lost to clean direct `M7_calm` by ear. Reopen only when a Russian-native TTS disentangles hero identity from emotion in a single synthesis pass (no VC stage) with explicit Russian stress support.

## Remaining generic voices (mostly closed by M7)

M7 (06.12) removed TeraTTS from the `f5` track by default: `0 (0.0%)` of 2,988 lines on the 5 core episodes, and on
unseen media `0/3,317` on TAR `S01E02–E05` and `0/670` on `Superman: Doomsday`. The groups listed here before are
handled as follows:

- mixed clusters — split per cue (`own_voice.split_mixed`, `stt/voice_split.py`, `cue_voices.f5.json`);
- speakers under 1 s of clean speech and other people without a usable clip — a native studio donor twin
  (`fallback: "donor"`, `models/espeech_donors`) instead of TeraTTS; whole speakers `>= 3.0 s` rejected for low
  agreeing speech are first retried on the Demucs vocal stem (`own_voice.demucs_recovery`);
- speakers of unknown gender — safe `gender="unknown"` unblock; the tribe "Kalo" named as a person — done 30.11
  (`nonpersons`);
- unnamed recurring voices across episodes — the existing cross-episode `ref_pool` (`stt/voice_bank.py`,
  `POOL_IDENTITY_STRONG = 0.78`), `identity_pool` cards stay out of `SeasonVoices`.

- source-gender fixes (08.12.2026, `docs/history.md`):
  - **LLM glossary vs acoustic voice gender (`speakers.voice_gender_reconcile: true`, `stt/speakers.py`,
    `stt/translate.py`):** high-confidence non-child acoustic voice estimates (`gender_conf >= 0.95`,
    `clean_s >= 5.0 s`, `p_child < 0.5`) now settle explicit male/female LLM conflicts on non-mixed cards unless
    confirmed by the season `cast`, `manual` override, or anime/Japanese opt-out; `stt/translate.py` puts cue `"g"` and
    speaker cards above glossary notes and re-translates full episodes on genuine male↔female card recasts.
    Offline check across 10 saved episodes (207 cards): reconciles **1/207** — *Dr. Murphy* (`S08` in *Superman:
    Doomsday*, `male -> female`, all 17 cues updated), 0 false reconciliations;
  - **own-voice guard against false per-line flips (`line_gender.own_voice_guard: true`, `stt/line_gender.py`,
    `stt/review.py`):** cancels clean flip candidates whose `resnet293-ft` voice print matches their own card-agreeing
    speaker (`agree >= 0.75` over `>= 5` scored clean lines including raw flips, `own_cos >= 0.25`, rank-#1 across
    people, margin `>= 0.05` over best opposite-gender centroid) and records a manual-check `own_voice_hint`.
    Read-only replay (`research/line_gender_guard_replay.py`, 10 saved episodes): cancels **4/60** saved flips
    (including *Frank* `#109` on TAR `S01E02`, `own_cos=0.541`, margin `+0.174`, `agree=0.936`), preserves **8/8**
    *Dr. Murphy* wrong-card flips.

- **SDH subtitle speaker hints & cast-safe name resolution (08.12.2026, `docs/history.md`):** fixed five real-world
  gaps in per-cue SDH label pinning (`stt/subtitles.py`, `stt/subtitle_hints.py`, `stt/cast.py`, `stt/voice_bank.py`,
  `stt/boundaries.py`, `stt/season_voices.py`): sequential `pin_pieces` preference for repeated/adjacent shouts,
  exact-block precedence over interleaved gap words, cast-aware `distinct_cast_members` anti-collision (fixing
  `Margaretta`/`Margarita`, `Brenda`/`Brennan`, `Kristin`/`Cristian`, `Sophie`/`Sophi`, `Jeff Probst`/`Jeff Varner`),
  local named-card matching and centroid-free pinned-only `P:<NAME>` states for short (`<10` words) cast SDH labels,
  plus occupational/event non-person labels (`MANAGER`, `VOTE`). Verified on temp copies of 9 episodes (`TAR S01E02–E05`,
  `Survivor S51E01–E05`): wrong pinned SDH lines dropped **39 → 5 of 1,433** (`97.3% → 99.65%`), `SCHEMA` bumped to
  `season-voices-v3`.

Still open:

- the remaining donor-twin lines are not the person's own voice (162 of 2,988 on the core set; M7 Wave 5 breakdown across
  3,987 lines: 151 donor lines total, 67% mixed-cluster tails, 19% cross-gender flips, 7% unassigned, only 7 lines = 0.18%
  under 1 s of clean speech).

## Approved queue results & next options (09.12.2026)

1. **A — Newer speaker models, ensembles & `SUPlime-L` — done (branch `feat/speaker-ensembles`, ready to push to `develop`; `docs/experiments.md`):**
   - Implemented `samresnet100` (`stt/_samresnet.py`, Apache-2.0, HF `HUB_WEIGHTS`), optional non-commercial `mect-b2-vb2`
     (`CC-BY-NC-SA-4.0`, kept outside git in `models/speaker/mect-b2-vb2/`), composable `+` ensembles, and graceful
     component fallback (`resolve_available_model`: `resnet293-ft+mect-b2-vb2` → `resnet293-ft` or `mect-b2-vb2` →
     `resnet293`; `samresnet100` is fetched from HF on first use, a failed fetch drops it) across
     `stt/refine_speakers.py`, `stt/transcribe.py`, `stt/run.py`, `ui/app_forms.py`, and `ui/dub_app.py`.
   - End-to-end leak-free `season_voices` on 6 unseen episodes (`S51E01–E03`, `AU10E01–E03`): **`resnet293-ft+mect-b2-vb2`**
     ranked #1 across every metric (**`74.76%`** SDH vs `72.94%` for `resnet293-ft`, `+1.82 pp`; lowest merges `35/116`;
     best Right Name `44.49%`; Viterbi `67.32%`; S20E01 F1 `82.59%`). **`resnet293-ft+samresnet100`** is the best
     auto-downloadable zero-ShareAlike ensemble (`73.50%` `season_voices`, `69.57%` Full LOO, `66.83%` Viterbi, `82.80%`
     S20E01 F1). Switched both `word_speakers.model` and `season_voices.model` defaults in `stt_config.json` to
     `resnet293-ft+mect-b2-vb2` (sharing one `words.emb.*.npz` cache and degrading cleanly when optional weights are absent);
     presets `fast`/`previous` and shows `anime`/`movie` keep `word_speakers.model: "resnet293"`. A season already in
     progress recounts its `season_voices` once on the new model (pin `"season_voices": {"model": "resnet293-ft"}` in
     the season settings to avoid it); weights installed later do not redo prepared first passes without
     `--force transcribe`; translated episodes stay protected.
   - `SUPlime-L` (`rewayai/suplime-large`) benchmarked on `S51E01`, `AU10E01`, `S20E01` (`suplime_report.md`): stronger
     raw on `S51E01` (`67.04%` vs `63.53%`) and `S20E01` (`F1 80.31%` vs `78.17%`), but 2.1× slower (`~6.3 min` vs
     `~2.9 min`), over-fragments casts (`27–31` speakers), and falls behind `DiariZen v2` after downstream `refine_turns`
     + ensemble Viterbi (`66.41%` vs `67.57%` on `S51E01`; `66.13%` vs `67.74%` on `AU10E01`; `83.12%` vs `82.83%` on
     `S20E01`). Kept `DiariZen v2` as default.
2. **B — Optional `Misha24-10/F5-TTS_RUSSIAN` v2 second-stage rescue fallback — merged to `origin/develop @ 40c6bc5`:**
   - Opt-in (`voiceover.engines.f5.rescue_fallback: false`, CC-BY-NC-4.0), lazy batch-end load after freeing ESpeech DiT
     (`3,224 MB` peak VRAM on GPU smoke test), strict cross-model `take_tier` gate, `fallback_pending` + `wav_sha` safe
     resume, dual cross-reviewed, `3,246 passed`.
3. **C — ASR follow-up (`GigaAM Multilingual v2` & `TheStageAI` Whisper) — closed (`docs/experiments.md`, `output/exp_radar_20261209/gigaam_v2_report.md`):**
   - **Russian `speech_check` (`m2_raw`):** cut retry flags `34 -> 23` of 52 worst historical flagged clips (12 false-flagged
     clips fixed, ~2–3 lines/episode), `0/6` noise hallucinations, **but** uses `7.4×` more VRAM (`3,410 MB` vs `458 MB`
     alongside ESpeech inside `f5_env`), runs `~1.8–2.6×` slower across 1,500–2,000 per-take checks/episode, has noisier
     RNNT word stretch (`1/50` clean clip falsely flagged `drawn_out`), and needs a custom loader bypassing `transformers 5`
     `meta` init. Kept `GigaAM-v3 ctc` as default; no integration planned.
   - **English ASR (`stt/asr.py` / `stt/fill.py`):** dropped — worse than `Whisper large-v3` on 16 hard shouts (`59.46%` vs
     `51.35%` WER) and 5-min TV windows (`S51E01` `32.01%` vs `28.59%`, `AU10E01` `6.37%` vs `4.31%`).
   - `TheStageAI/thewhisper-large-v3-turbo`: skipped (encrypted per-GPU-SKU `.enc` blobs behind proprietary SDK, no `4070 Ti SUPER`).

## Listening and reference follow-ups

- Optional ear check for M2C reference candidates (`output/exp_m2_20261129/ref_selection/`: Russell, Parvati, Richard
  Hatch, Brady, Ana, Alexis).
- Voiced seasons awaiting listening (see the run-state notes): S51 re-voiced 23.11, S48, S01E01, S20 rebuild.

## Smaller open items

- **Russian stress pipeline audit & fixes (08.12.2026, `docs/history.md`):** fixed `fill_dictionary_stress` false
  `moved`-stress skips (`50/55` skips across 14 episodes were false positives like `Р+од-Айленда`, `Н+ет, только`),
  added single-vowel ONNX `guess_stress` normalization + fallback (eliminating double-`+` like `Д+ев+ином`/`с+уперс+ила`
  and unstressed unknown words like `батока`/`Эртвью` that silently bypassed `TeraAnaly`), and patched broken upstream
  RUAccent dictionary/homograph tables (`поняла`, `добрались`, `тонущих`, `велики`, `начала`), bumping
  `prepare_version` `4 -> 5`. Across 14 saved episodes (`58,944` words): double-`+` **`10 → 0`**, accidental unstressed
  multi-vowel words **`82 → 0`** (only 5 genuine `н+е было` pairs remain). Optional external `RuVoice` comparison
  remains low-priority (Windows/Android port; `silero-stress` + 3-LLM vote already cover homographs/names).
- **Shouts — `MAI-Transcribe-2` vs local Whisper check done (08.12.2026, `output/exp_mai_check/report.md`, 17 clips):**
  parity on 16 hard shouts (both right 5, both garbled 6–7, MAI 2–3 wins, Whisper 2 wins incl. MAI nonsense `"gorge."`
  on `"Come on!"`); on pure noise both hallucinated, while MAI lacks word confidence scores and hit `HTTP 429` after ~8
  short requests. Dropped: no OpenRouter ASR backend planned in `stt.asr`.
- Low-priority / future watch list (09.12.2026): `usunrise88/NormNorm` (fast Rust rule normalizer; not needed now while
  only `0.02%` of dubbing cues contain digits, useful only for digit-heavy external Russian SRTs), `vovanphuc/HarmoChrono`
  (48 kHz ONNX speech isolator; possible future alternative to `Demucs` in `own_voice.demucs_recovery`). Skipped:
  `saarus72/russian_text_normalizer` (820M FRED-T5, slower and weaker on dates/units than `rutextnorm` + `ru-normalizr`)
  and `suyash-singh101/fast-dpdfnet` (tiny call-denoiser, weaker than Demucs on TV mixes and risks degrading timbre).
- Tips from Telegram and 4pda still untested: `docs/history.md` §6.

## Not planned / deferred

- Old-season non-SDH speaker micro-tweaks (re-grouping turns with DiariZen cluster bonus, card persons as extra Viterbi
  states `+0.5–1 pp`, LavaSR fine-tune): dropped by user on 08.12.2026 (too small gain for complexity; old seasons sound fine).
- MOSS-Transcribe-Diarize as a third ASR fusion input (not better than Cohere + Whisper: 9.6% vs 9.1% WER).
- Nemotron-3-Diarization: at most 8 speakers; episodes have 16-21.
