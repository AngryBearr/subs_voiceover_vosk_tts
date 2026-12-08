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
- **Still open from M6C:** fine-tuning or calibrating the gender classifier (`stt/line_gender.py`) on distorted
  speech, crying and voice imitations (see "Remaining generic voices" below).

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

### M8: emotional character voiceover — in progress (branch `feat/emotional-voiceover-research`, started 07.12.2026)

- **Scope & working rule:** add audible, natural delivery variation to English -> Russian character voiceover
  (reality TV + acted movies; anime deferred). During experimentation and iteration, evaluate on **short,
  speech-rich representative clips** (mixing expressive/complex moments with ordinary dialogue) so GPU runs stay
  fast and the user can inspect more samples; reserve **full-episode runs strictly for final long-distance
  verification** once a design wins. Keep original episode folders strictly read-only.
- **Consilium & model research verdict (07.12.2026; Sol 6.2 / Astra 6.2 / Opus 5.5 / Fable 5.2 + Neon landscape
  survey):**
  - Keep **ESpeech (`ESpeech-TTS-1_RL-V2`)** as the final Russian renderer so `+` stress marks, `fix_duration`
    timing, zero-accent Russian, GigaAM + TeraAnaly verification, and cache compatibility remain intact.
  - Before building any 3-hop synthetic English generator (`Hero EN -> EN Emo-TTS -> X-Voice -> ESpeech`), falsify
    the downstream links first using existing local models (`ESpeech` and `X-Voice`): how much delivery/arousal
    survives `RU ref -> ESpeech` and `Real EN -> X-Voice -> ESpeech`, and whether our current CER/similarity take
    selection systematically picks the calmest take (selection washout).
  - Existing repo leverage: 35 studio Russian donors in `models/espeech_donors` already have paired
    `calm`/`energetic` clips (manifest shows ~55% arousal transfer in the right direction for 31/35);
    `stt/voice_profile.py` already runs `audeering` Arousal/Dominance/Valence; `GigaAM-Emo` is installed in
    `subs_env` and `f5_env`; `stt/acoustic.py` AST already includes `Whispering`, `Sigh`, `Crying, sobbing`,
    `Laughter`; `voiceover/xvoice_worker.py` currently forces `denoise_ref=True` and `cfg_strength=2.5` (Stage 2
    drop-text), leaving `denoise_ref=False`, higher `cfg_strength` (3.0–3.5), and `Stage 1` (with `ref_text`) as
    zero-model levers to test.
  - Top open-weights candidates (<=16 GB VRAM on RTX 4070 Ti SUPER) if Wave 0A/0B justify Wave 0C:
    1. `IndexTeam/IndexTTS-2.5` (6–8 GB BF16, EN/ZH, disentangled `spk_audio_prompt` + `emo_audio_prompt` or 8D
       `emo_vector` + `emo_alpha` or `emo_text`) for Stage 1 (`A′` audio-prompted and `A` text-prompted).
    2. `fishaudio/s2-pro` (Research/NC, 8–14 GB in FP8/INT8/4-bit, RU+EN inline tags `[whisper]`, `[angry]`,
       `[shouting]`, `[sigh]`) as both a **2-hop RU-ref bypass** (`S2-Pro RU emo ref -> ESpeech`, skipping X-Voice)
       and a direct-RU ceiling control on extreme lines.
    3. `stepfun-ai/Step-Audio-EditX` (Apache-2.0, 8-bit) optional backup for re-coloring real hero audio.
- **Staged plan & gates:**
  - **Wave 0A — done (07.12.2026, GO, `research/exp_m8_w0a_espeech.py`, `output/exp_m8_w0/w0a/report_0a.md`):**
    6 balanced studio donors × 4 RU lines (`96 fixed_seed` + `48 prod_retry`). Pure RU->RU ESpeech transferred
    **60.9%** median arousal (`100%` direction on `fixed_seed`, `61.8%` on `prod_retry`, `GigaAM-Emo` `neutral -0.369
    -> angry +0.228 / positive +0.154`) with **`0.000` CER, `0%` stress errors (homographs clean), `0%` audio flags,
    `0%` rescue**, and zero retry washout (`washout_ratio = 1.014`). Cross-mood `cos(ener_out, calm_ref) = 0.660`
    reached **87%** of the real human cross-mood ceiling (`0.759`; same-mood fidelity `0.827 -> 0.794`).
  - **Wave 0B — done (07.12.2026, rejected by ear due to distortion, `research/exp_m8_w0b_xvoice.py`,
    `output/exp_m8_w0/w0b/report_0b.md`):** 6 characters (3M/3F across *Superman: Doomsday*, *TAR S01E02*,
    *Survivor S50E02*) with identical neutral RU reference text (`144` X-Voice takes, `0.000` CER, `0` defects).
    - Turning off `denoise_ref` + raising `cfg_strength` to `3.2` boosted X-Voice cross-lingual arousal retention
      from **48% -> 67%** (`+19 pp`), and end-to-end `B_tuned` kept **41% overall** (`47%` Superman, `62%` TAR,
      `0.007` CER, `0/3` wrong stress), while `D_best_take` (calm ref, 4 seeds) kept only **8%** (closed as standalone).
    - **Ear verdict & root cause:** audible emotion appeared, but feeding Demucs-separated peak field screams into
      `X-Voice (denoise_ref=False, cfg=3.2)` pushed male F0 up **+13..+15 st (over an octave)** (`cos_centroid 0.50
      -> 0.38`), distorting voices strongly. Dropped raw field-scream cloning in favor of clean Wave 0C models.
  - **Wave 0C — short-clip shoot-out (07.12.2026, 4 chars across *Superman*, *TAR*, *Survivor*; ear check ready):**
    - **Track 0C-1 — done (`IndexTeam/IndexTTS-2.5` -> clean `X-Voice cfg=2.5` -> `ESpeech`, `research/exp_m8_w0c_indextts.py`,
      `output/exp_m8_w0/w0c_indextts/report_0c_indextts.md`):** `5.44 GB` VRAM, `0` errors. Eliminated Wave 0B's
      octave jump (`+1.0 st` mean F0 shift vs `M7_calm`, `cos_centroid = 0.49` identical to `M7_calm`, `0.000` CER,
      `0/2` wrong stress, `0` defects). Moderate expressive gain at conservative `emo_alpha=0.55` +
      `normalize_emo_vec=True`: **83%** retention on TAR (Lenny, `Δ+0.246`), `~29–30%` on Superman (Perry/Lois),
      `-42%` on Survivor (Christian, whose M7 baseline was already `0.755`), overall `23%` (`A_vec`) / `9%` (`A_audio`).
      Soft lines mixed (Lois `-0.033`, Christian `+0.054`).
    - **Track 0C-2 — done (`fishaudio/s2-pro` 4B, 3-phase VRAM-isolated worker `research/fish_exp_worker.py`,
      `research/exp_m8_w0c_fish.py`, `output/exp_m8_w0/w0c_fish/report_0c_fish.md`):** `9.8 GB` peak VRAM, `52/52`
      takes (`0` errors, `409 s`).
      - **Strong on soft/whisper (4/4 chars):** `Fish_bypass_ESpeech` (2-hop RU ref -> ESpeech, skipping X-Voice!)
        achieved **63% soft retention** (`Δ -0.097`, `F0 -2.0 st`, `cos_M7 = 0.73`, `CER 0.005`, `0/12` all-word stress
        errors, exact ESpeech timing); `Fish_direct_RU` reached **86% soft retention** (`Δ -0.133`, `F0 -4.6 st`).
      - **Flat on expressive with mild `[excited]` tag only:** cloning the calm M7 RU ref anchored arousal
        (`-11%` bypass / `-9%` direct, `F0 0.0 st`); stronger tags (`[shouting]` / `[angry]`) not yet tested.
      - **Direct RU quality vs timing:** surprisingly clean Russian (`0.000` CER on expressive/neutral, **`0/55`
        all-word stress errors**), but no `fix_duration` caused window overflows on `3/8` expressive & `1/4` neutral
        lines (`Fish_bypass_ESpeech` had `0/8` expressive overflows).
    - **Pending user ear check & targeted follow-ups:** listen to `IndexTTS-2.5` vs `Fish S2-Pro` scene mixes; if
      promising, quick 3–5 min follow-ups available (`IndexTTS` higher `emo_alpha=0.80`; `Fish` stronger tags
      `[shouting]`/`[angry]`; or backup Track 0C-3 `Step-Audio-EditX-AWQ-4bit`).
  - **Wave 0D — done (07–08.12.2026, 18-scene video-synced blind listening, `research/exp_m8_w0d_blind.py`,
    `output/exp_m8_w0/w0d_blind/blind_pack/results_decoded.md`):** 18/18 scenes fully rated blind across 6 characters
    (3M/3F, 3 shows) and 5 emotions (`4 angry`, `4 excited`, `4 sad`, `4 whisper`, `2 neutral`), with synced muted
    video + English original + randomized A/B/C/D scene mixes (`0` leaks, `0` duplicates).
    - **Overall blind scores (normalized 0–100% / mean / head-to-head vs `M7_calm`):**
      1. **`Fish_bypass_ESpeech`**: **81%** (`mean 3.31`, `9` 1st places, `4W / 7T / 5L` vs M7, `1` defect tag).
      2. **`M7_calm`** *(current prod)*: **81%** (`mean 3.17`, `12` 1st places, `15/18` «Попал в эмоцию», `2` defect tags).
      3. **`Fish_direct_RU`**: **69%** (`mean 2.83`, `8` 1st places, `5W / 5T / 8L` vs M7, `6` «Ровно», `1` defect tag).
      4. **`IndexTTS_vec`** (`emo_alpha=0.80` -> X-Voice -> ESpeech): **69%** (`mean 3.08`, `5` 1st places, `2W / 4T / 7L` vs M7, `4` defect tags).
    - **By emotion:** `angry` -> `Fish_bypass_ESpeech` **75%** / `Fish_direct_RU` **75%** (`2W/1T/1L`) vs `M7` 71% (`IndexTTS` 33%); `whisper` -> `Fish_direct_RU` **92%** (`2W/1T/1L`, 4/4 emotion hits) vs `M7` 83% / `Fish_bypass` 83% (`IndexTTS` 58%); `excited` -> `M7` **92%** (`IndexTTS` 89%, `Fish_bypass` 83%, `Fish_direct` 62%); `sad` -> `M7` **92%** (`Fish_bypass` 83%, `IndexTTS` 83%, `Fish_direct` 58%).
    - **Diagnostic verdict (pre-registered gate NOT met yet):**
      - **3-hop `IndexTTS -> X-Voice -> ESpeech` eliminated:** listener repeatedly praised emotion capture (`g02`, `g05`, `g13`, `g18`) but rejected cumulative muffled/echo/robotic audio degradation across 3 cloning hops.
      - **`Fish_direct_RU`** impressed on real whispers (`92%`), angry shouts (`g08`, `g11`), and audible sighs (`g03`, `g13`), but was too inconsistent (`6` flat takes, occasional robotic tone & cutoff/overflow) for general use.
      - **`Fish_bypass_ESpeech`** preserved clean ESpeech audio and led on Survivor (`80% vs 67%`), Lois (`100%`), and Rick (`83% vs 44%`), yet tied `M7_calm` overall (`4W / 7T / 5L`) because ESpeech smooths out subtle Fish details (breaths/whispers) and calm-ref cloning limits high-energy range.
      - **Key takeaway:** current `M7_calm` already scores `81%` (`15/18` emotion hits) because clean Russian timbre + punctuation + `-12 dB` English original carries most scenes; adding an 11 GB model is not justified without a clearer win (options: test `Step-Audio-EditX` in-place audio editing / narrow `whisper`+`angry` polish, or pause M8 and return to higher-ROI backlog).
  - **Wave 1 (gated on Wave 0):** speaker-relative multimodal delivery detector (`neutral` / `raised` / `shout` /
    `soft` / `whisper`, intensity `0–2`) fusing acoustic baseline deviations + $0 LLM context tag in
    `stt/translate.py` (`>=85%` precision, `<=5%` false triggers on neutral speech).
  - **Wave 2–3 (gated on Wave 0–1):** winning synthesis & per-cue routing (`cue_voices.f5.json`, neutral lines
    byte-for-byte unchanged, `mood_fallback` to neutral M7 take), `corrections.json` `mood` override, UI &
    `line_preview`.
  - **Wave 4 (final verification only):** full-episode end-to-end validation, blind ear check, triple cross-review,
    and merge to `develop`.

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

Still open:

- the remaining donor-twin lines are not the person's own voice (162 of 2,988 on the core set, `<1 s` tails and
  cameos; 55 of 869 on TAR `S01E02`, then `6–17` per episode (`0.7%–2.1%`) on `S01E03–E05` as the season bank
  fills; 63 of 670 on `Superman: Doomsday`);
- known false gender flips that are kept in the own voice rather than fixed at the source:
  - Frank `#109` on TAR `S01E02` — a false flip by the gender classifier; the fix is the open M6C piece,
    fine-tuning or calibrating `stt/line_gender.py` on distorted speech, crying and voice imitations;
  - the 6 `own_retain` lines of Dr. Murphy in `Superman: Doomsday` — not an acoustic misread: the LLM glossary
    gender was wrong and overrode `voice_gender="female"` (`0.981`);
- subtitle labels as hints where they exist.

## Listening and reference follow-ups

- Optional follow-up after M3: `Misha24-10/F5-TTS_RUSSIAN` v2 (CC-BY-NC-4.0, 86% on flagged lines / 87% on
  stress in the 30.11 blind pack) as an opt-in second-stage fallback only for the rare lines that stay flagged
  after ESpeech's rescue ladder; optional ear check for M2C reference candidates
  (`output/exp_m2_20261129/ref_selection/`: Russell, Parvati, Richard Hatch, Brady, Ana, Alexis).
- Voiced seasons awaiting listening (see the run-state notes): S51 re-voiced 23.11, S48, S01E01, S20 rebuild.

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
