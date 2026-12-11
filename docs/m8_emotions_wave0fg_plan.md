# M8 follow-up plan: Wave 0F (whisper) -> Wave 0G (reference factory) -> conditional Wave 0H (steering)

> **ARCHIVED / COMPLETED (11.12.2026):** Waves 0F, 0G, 0H (and follow-up moonshot Waves 0I–0K) were all executed and
> closed out; raw outputs in `output/exp_m8_w0/` and temporary dirs (`tmp_world_env`, `tmp_seedvc`, `tmp_zonos3`,
> `models/dialogs_ru_raw`) were deleted on 10–11.12.2026. Final metrics, blind-listening verdicts, and the new
> real-emotion-bank roadmap direction are recorded in `docs/experiments.md`, `docs/history.md`, and `docs/roadmap.md`.

Original handoff plan (09.12.2026): This file was a
self-contained handoff for a fresh orchestrator thread: every path, scene id and command below was checked on disk
on 09.12.2026 unless it is marked **(new)** (to be created) or **(verify)** (cannot be checked offline).

Rules that hold for every wave: no production code changes (`stt/`, `voiceover/`, `utils/`, `ui/` stay untouched;
research code goes to `research/`, results to `output/exp_m8_w0/`), short fragments only (the 0D scene set), one GPU
job at a time, and nothing ships without the user's blind listening.

## 1. Goal and context: why M8 re-opens for two targeted probes

M8 (emotional character voiceover) was paused on 08.12.2026 after Waves 0A-0E (`docs/experiments.md`, section
"Emotional character voiceover (M8 Wave 0A–0E, 07–08.12.2026)"; roadmap section "M8"). The pause verdict was "wait
for a native Russian emotional TTS". Two narrow gaps in the 0D blind results justify two cheap probes before waiting:

| Wave | What it tested | Result that matters here |
|---|---|---|
| 0A | Studio Russian donor `energetic` clip -> ESpeech (`models/espeech_donors`, 6 donors x 4 lines) | **ESpeech carries emotion well:** `60.9%` median arousal transfer, `100%` direction, `0.000` CER, `0%` stress errors, `0` defects. **Failed only on voice continuity:** `continuity_delta = -0.167` (gate `-0.05`) - the energetic clip is a different voice moment, so the output drifts from the speaker. Report: `output/exp_m8_w0/w0a/report_0a.md` |
| 0B | Real English emotional clips -> X-Voice (`cfg_strength=3.2`) -> ESpeech | Emotion appeared but field screams pushed male F0 `+13..+15 st` (shrill), `cos_centroid 0.50 -> 0.38`. Rejected by ear |
| 0C-1 | IndexTTS-2.5 -> X-Voice -> ESpeech (3 hops) | Clean metrics, moderate emotion; in 0D blind `69%`, muffled/echo/robotic |
| 0C-2 | Fish Audio S2-Pro (`[whisper]`, `[excited]` tags) | Soft/whisper strong; direct Russian has no `fix_duration` (overflowed `3/8` expressive windows) |
| 0D | 18-scene video-synced blind pack (`output/exp_m8_w0/w0d_blind/blind_pack/results_decoded.md`) | Overall `M7_calm` **81%** = `Fish_bypass_ESpeech` 81% > `Fish_direct_RU` 69% = `IndexTTS_vec` 69%. By emotion: `sad` M7 **92%**, `excited` M7 **92%**, `angry` Fish 75% vs M7 **71%**, **`whisper` `Fish_direct_RU` 92% vs M7 83%** |
| 0E | Step-Audio-EditX in-place editing | English control fine, Russian garbled (CER `0.20–0.44`). Hard NO-GO |

What this means:

- **Today's calm production voice (`M7_calm`) is already good on `sad` and `excited`.** There is no point in more
  general "emotion" work there.
- **The real gap is `whisper`** (Fish direct was the only arm that actually whispered, `92%` vs M7 `83%`) and a small
  gap on **`angry`** (`75%` vs `71%`).
- **0A proved the ESpeech link works** when the reference is clean studio Russian; its only failure was that the
  donor's timbre replaced the hero's. Wave 0G attacks exactly that: put the hero's timbre into the emotional donor
  clip *before* ESpeech sees it.

### Reusable assets already on disk (checked 09.12.2026)

| Asset | Path | Notes |
|---|---|---|
| 0D scene selection | `output/exp_m8_w0/w0d_blind/scenes_selection.json` | schema `m8_w0d_scenes/1`; `shows`, `characters` (with `calm_ru_wav`, `calm_ru_text`, `calm_en_wav`), `scenes` (with `start_s`, `end_s`, `text_en`, `text_ru`) |
| Human-readable scene table | `output/exp_m8_w0/w0d_blind/scenes_summary.md` | arousal, F0, caveats (no trained whispers exist in these episodes) |
| Prepared lines | `output/exp_m8_w0/w0d_blind/prepare.json` | per scene: `tts_text` with `+` stress, `f5_duration` (the `fix_duration` ESpeech got), `window_s` (line slot), `win_start` / `win_end` (10-14 s scene window), `onset_s` |
| Calm voice measurements | `output/exp_m8_w0/w0d_blind/calm.json` | per character: resnet293-ft `centroid` etc. |
| Per-arm metrics | `output/exp_m8_w0/w0d_blind/espeech.json` | `arms`, `scenes.<id>.arms.<arm>`: `wav`, `cer`, `heard`, `stress_*`, `arousal`, `emo`, `f0_median_hz`, `voiced_ratio`, `cos_*` |
| `M7_calm` WAVs (all 18) | `output/exp_m8_w0/w0d_blind/espeech_final/M7_calm/<scene>__M7_calm.wav` | baseline for every wave |
| `Fish_bypass_ESpeech` / `IndexTTS_vec` WAVs | `output/exp_m8_w0/w0d_blind/espeech_final/{Fish_bypass_ESpeech,IndexTTS_vec}/` | 16 / 13 scenes |
| `Fish_direct_RU` takes | `output/exp_m8_w0/w0d_blind/fish_final/<scene>__direct_<tag>__s200{1,2}.wav` (+ `.native.wav`) | whisper scenes: `__direct_whisper__s2001/s2002`; neutral: `__direct_plain__` |
| Per-scene pack sources | `output/exp_m8_w0/w0d_blind/pack_src/<scene>/` | `orig.wav`, `scene.mp4`, `M7_calm.wav`, `Fish_direct_RU.wav` (chosen take), and the other arms; already cut to the scene window |
| 0D blind pack + decoded ratings | `output/exp_m8_w0/w0d_blind/blind_pack/` (`key.json`, `ratings.json`, `results_decoded.md`) | read-only reference; never rebuild it |
| Emotional Russian refs from 0D | `output/exp_m8_w0/w0d_blind/refs_ru/<character>__<emotion>__{fish,xv}.wav` | Fish / X-Voice emotional refs per hero |
| Hero calm Russian refs (what `M7_calm` clones) | see table in Phase 1 | on `/media/angrybear/new_large_storage/...` |
| Paired studio donors | `models/espeech_donors/` (`donors_manifest.json`, 196 files) | `<id>.wav` + `<id>.txt` (calm) and `<id>.energetic.wav/.txt`. Only **two** Dialogs donors exist locally: `dialogs_D_neutral` (male) and `dialogs_masha` (female), source `langswap/dialogs-ru-emotional-conversations`, license OpenRAIL. **No whisper / sad / screamed clips are on disk**; the raw dataset is not downloaded |
| 0A donor set | `output/exp_m8_w0/w0a/report_0a.md` | `dialogs_D_neutral`, `book_evgenii_lebedev`, `book_ivan_zlatoustov` (M); `book_tatyana_morozova`, `dialogs_masha`, `rvoices_female_shestakova_svetlana` (F) |
| GigaAM checkpoints | `~/.cache/gigaam/emo.ckpt`, `v3_ctc.ckpt`, `v3_e2e_rnnt.ckpt` | GigaAM-Emo (arousal sanity) and GigaAM-v3 ASR (CER) |
| Harnesses | `research/exp_m8_w0a_espeech.py` (1107 lines), `exp_m8_w0b_xvoice.py`, `exp_m8_w0c_fish.py`, `exp_m8_w0c_indextts.py`, `exp_m8_w0d_blind.py` (1294 lines) | see "Code to reuse" below |
| Environments | `subs_env` (scoring, packs), `f5_env` (ESpeech via `voiceover/f5_worker.py`), `xvoice_env` | `pyworld` is **not** installed anywhere; no Seed-VC env or weights remain (`seedvc_env` / `models/seedvc` from 20.11 are gone) |
| GPU | RTX 4070 Ti SUPER, 16 GB | one job at a time |

### Code to reuse (do not copy-paste; import)

- `research/exp_m8_w0a_espeech.py`: `run_f5_worker(job_path, results_path, log_path)` (runs
  `f5_env/bin/python -m voiceover.f5_worker job results`), `build_job`-style job items, `postprocess`,
  `normalize_loudness`, `ModelScorer` (audeering arousal/valence, GigaAM-Emo via `gigaam_emo_probs`, resnet293-ft
  similarity, GigaAM CER, TeraAnaly stress check, acoustic flags), `cosine`.
- `research/exp_m8_w0d_blind.py`: `load_selection`, `scene_window`, `cut_video`, `find_leaks`, `stage_pack` (builds
  the video-synced blind pack via `ui.blind_listen.write_pack_manifest` / `ManifestGroup` / `ManifestVariant` /
  `check_duplicates`: muted video, English original at -16 LUFS, each arm = Russian line over the original ducked
  12 dB, exact window length), `w0ci.Scorer0C` (the scorer 0D used).
- Pack viewer: `subs_env/bin/python -m ui.blind_listen <pack_dir>`.

Conventions of the existing harnesses (follow them): module docstring with the exact command, `argparse` with
`--out-dir`, `--dry-run` (checks inputs, writes nothing, exit 1 on `MISSING`), `--force`, `--stop-after <stage>`;
each stage writes one JSON and is skipped when it exists; atomic writes via `utils.atomic_io.write_text_atomic`;
JSON in UTF-8 with `ensure_ascii=False`; typed code; one model load per stage; a `report_*.json` + `report_*.md` at
the end.

## 2. Phase 1 - Wave 0F: fast whisper suite (~30-45 min, zero production code edits)

**Question:** can we get a real whisper on whisper lines while keeping the exact text, `+` stress and timing of the
current ESpeech line?

### Scenes (all from `output/exp_m8_w0/w0d_blind/`)

| scene id | character (sex) | Russian line | `tts_text` / `window_s` source |
|---|---|---|---|
| `g05_superman_perry_whisper_c213` | Perry White (M) | «Сейчас не до Лютора.» | `prepare.json` |
| `g06_superman_perry_whisper_c292` | Perry White (M) | «Береги себя, Лейн.» (`Берег+и себ+я, Л+ейн.`, `f5_duration 1.45`, `window_s 2.335`) | `prepare.json` |
| `g07_superman_lex_whisper_c532` | Lex Luthor (M) | «Кто-то большой и сильный.» | `prepare.json` |
| `g15_survivor_genevieve_whisper_c298` | Genevieve Mushaluk (F) | «Как стыдно. Прости, Обри.» | `prepare.json` |
| control `g12_tar_leslie_neutral_c782` | Leslie (F) | «Но да, бежать незачем.» | `prepare.json` |
| control `g18_survivor_rick_neutral_c387` | Rick Devens (M) | «Если снова пойдём на совет племени, под ударом, скорее, Оззи.» | `prepare.json` |

Caveat from `scenes_summary.md`: these episodes hold no trained whisper; the four are the most hushed lines
(very low level, no voiced pitch). The reserve line Perry cue 214 («Пойдём, Лоис.», AST Whispering 0.31) was left
out of 0D by the 3-word rule; it may be added as a 5th whisper scene only if the user agrees.

Hero calm Russian references (`calm_ru_wav` in `scenes_selection.json`, all present):

- Perry `S02`, Lex `S01`, Lois `S03`: `/media/angrybear/new_large_storage/exp_m7_wave5_verify/Superman_Doomsday_2007/movie.Superman.Doomsday.2007/own_voice/S0{2,1,3}.ru.wav`
- Leslie: `/media/angrybear/new_large_storage/exp_m7_wave5_verify/Amazing_Race_S01/amazing_race.Season 01.references/Leslie.ru.wav`
- Genevieve, Rick: `/media/angrybear/new_large_storage/STT_listen_2026-12-02_m6/Survivor_S50/Season_50.references/{Genevieve_Mushaluk,Rick_Devens}.ru.wav`

### Harness

`research/exp_m8_w0f_whisper.py` **(new)** -> `output/exp_m8_w0/w0f_whisper/` **(new)**:

```
subs_env/bin/python -m research.exp_m8_w0f_whisper \
    --selection output/exp_m8_w0/w0d_blind/scenes_selection.json \
    --out-dir output/exp_m8_w0/w0f_whisper \
    [--stop-after donors|f1|f2|f3|score|pack] [--dry-run] [--force]
```

Stages: `donors.json` -> `f1.json` -> `f2.json` -> `f3.json` -> `score.json` -> `blind_pack/` -> `report_0f.{json,md}`.

### Arms

**0F-1 - Russian whisper donor -> ESpeech (`0A+`, no new weights).**

1. Download (once, into a fresh empty folder, e.g. `~/subs_voiceover_shared/models/dialogs_ru_raw/` **(new)**)
   only the `whispered` split/files of `langswap/dialogs-ru-emotional-conversations` (OpenRAIL, 44.1 kHz). Confirm
   the exact emotion label names on the dataset card **(verify)**; the brief assumes `whispered`, `angry`,
   `screamed`, `sad`. Read downloaded files with `python -I`; never execute anything from the dataset folder.
2. Pick 1 male + 1 female clip, 5-9 s, one speaker, no overlap, clean ending; keep the transcript. Prefer the same
   speakers as the local donors `dialogs_D_neutral` / `dialogs_masha` so 0G can reuse them.
3. ESpeech (`voiceover.f5_worker` in `f5_env`, via `run_f5_worker` from 0A) says each scene's `tts_text` with
   `fix_duration = f5_duration` from `prepare.json`, reference = the same-sex whisper donor, same post-processing as
   0A/0D (`postprocess`, loudness). 2 seeds per scene, keep the cleaner by CER then flags (as 0D did).
4. What it answers: does ESpeech whisper cleanly from a whisper reference, and is the voice change audible in a
   whisper (unvoiced speech hides much of the timbre)?

**0F-2 - WORLD-vocoder whisper over `M7_calm` (CPU only).**

1. Temporary venv outside `subs_env`: `uv venv ~/subs_voiceover_shared/tmp_world_env && uv pip install --python
   ~/subs_voiceover_shared/tmp_world_env/bin/python pyworld soundfile numpy` **(new)**. Never install `pyworld` into
   `subs_env`; delete the venv after the verdict.
2. For each scene: read `espeech_final/M7_calm/<scene>__M7_calm.wav`, `pyworld.wav2world` -> set `f0 = 0`
   everywhere (unvoiced), aperiodicity `ap = 1`, keep the spectral envelope `sp` but apply a gentle high-frequency
   tilt (+3..+6 dB above ~2 kHz, "phantom silhouette" of a whisper) and lower the low end; resynthesise; match RMS
   to a whisper target (about 8-12 dB below the M7 take, then loudness-normalised in the mix like other arms).
3. Sample count is kept exactly, so text, `+` stress and millisecond timing are identical to `M7_calm`.
4. Two variants are allowed (`tilt_low`, `tilt_high`); pick one by objective checks before the pack.

**0F-3 - `Fish_direct_RU` whisper fitted with `atempo`.**

1. Source: `output/exp_m8_w0/w0d_blind/pack_src/<scene>/Fish_direct_RU.wav` is already cut to the scene window, so
   take the line-level take instead: `fish_final/<scene>__direct_whisper__s2001.wav` / `__s2002.wav` (use the one 0D
   chose - `fish.json` -> `direct_picks`).
2. Trim edges (same trim settings as `prepare.json` `shows.<show>.f5.trim`), then if the take is longer than
   `window_s`, apply `ffmpeg -af atempo=<len/window_s>` (cap at 1.35; above that mark the scene as `overflow`).
   Whisper has no pitch, so tempo change leaves few artefacts.
3. Controls `g12`/`g18`: use `__direct_plain__` takes with the same fitting, to measure what the fitter does to normal
   speech.

### Objective checks (`score.json`, `subs_env`)

Per arm per scene, reusing `ModelScorer` / `Scorer0C`:

- **window overflow** = take length > `window_s`: must be `0` for 0F-1/0F-2 and after fitting for 0F-3;
- loudness (RMS dBFS and LUFS) vs the M7 take: a whisper should be quieter before mix normalisation;
- **voicing ratio** (`voiced_ratio`, pyin) and median F0: a whisper should have voiced ratio near 0 (M7 `g06` is
  `0.4`+);
- GigaAM-v3 CER and missing words. Note: ASR is weaker on whispers; treat CER up to `0.10` as a warning, not a fail,
  and listen to every flagged take;
- stress check (TeraAnaly) on 0F-1 only (0F-2 inherits M7's stress);
- acoustic flags (clipping, buzz, robotic) from the scorer; resnet293-ft `cos_centroid` vs the hero (informative only
  for whispers);
- for 0F-1: `cos` vs `M7_calm` take of the same scene (how far the voice moved).

### Mini blind pack

Built by calling `stage_pack`-equivalent code from `exp_m8_w0d_blind` (same window, same `-12 dB` ducking, same
`-16 LUFS`, video from `pack_src/<scene>/scene.mp4` or re-cut with `cut_video`). 6 groups (4 whisper + 2 controls),
arms per group: `M7_calm`, `0F-1`, `0F-2`, `0F-3`, plus the 0D `Fish_direct_RU` take as a baseline (for whisper
scenes `0F-3` and `Fish_direct_RU` differ only by fitting; keep both only if the fitted take differs audibly,
otherwise drop the duplicate - `check_duplicates` will tell). Letters randomised, names only in `key.json`,
`find_leaks` must be empty. Viewer: `subs_env/bin/python -m ui.blind_listen output/exp_m8_w0/w0f_whisper/blind_pack`.

### Pre-registered gate (whisper-only production option)

A 0F arm becomes a candidate for a "whisper lines only" production option when **all** hold:

1. objective: `0` overflow, voiced ratio clearly lower than M7 on all 4 whisper scenes, `0` acoustic flags,
   0F-1 stress errors `0`;
2. blind: wins or ties against `M7_calm` on `>= 3/4` whisper scenes, loses on `<= 1/4`, and its score on the whisper
   group is `>= 90%` (the 0D `Fish_direct_RU` level);
3. controls: the same processing on `g12`/`g18` is clearly rated worse than M7 (this is expected and fine: it proves
   the option must be limited to lines tagged `whisper`), or equal - never better-than-M7 claims from 2 controls.

If no arm passes: record the result in `docs/experiments.md` and keep whispers on `M7_calm`. If one passes: write a
short integration proposal (where the `whisper` tag comes from, how many lines per episode it touches) and stop for
the user - no production code in this wave.

## 3. Phase 2 - Wave 0G: audio-to-audio "emotional reference factory" (~1.5-2 h, <=6 GB VRAM)

### Hypothesis

0A showed that ESpeech copies emotion from a clean studio Russian reference, and that the only problem was the
foreign timbre. So: take studio Russian emotional donor clips (Dialogs `whispered`, `angry`, `screamed`, `sad` from
the dataset, plus the local paired donors `dialogs_D_neutral` / `dialogs_masha` `.energetic.wav`), convert each one
**once per hero x emotion** into the hero's timbre with Seed-VC, and use that converted clip as the ESpeech
reference. The target timbre for Seed-VC is the **hero's calm Russian reference** (`calm_ru_wav`, the clip
`M7_calm` already clones), **not** the English clip - the 20.11 study showed the English prompt carries the accent
into Seed-VC.

Converters:

- **Seed-VC v1** (Whisper content features, the 20.11 model);
- **Seed-VC v2** (CFM + AR) with `--convert-style false` = timbre only, keep the donor's delivery.
  Check the exact CLI flag names in the pinned repo **(verify)**.

### Why this is not a repeat of an earlier failure

- **20.11 per-line Seed-VC** (bad on 8 of 12, "accent, artifacts, lisping"): there Seed-VC output was the line the
  viewer heard. Here Seed-VC only makes a 5-9 s *reference*; ESpeech then re-synthesises the line with clean Russian
  phonemes, `+` stress and exact `fix_duration`. VC artefacts in the reference mostly do not survive cloning (0C-2
  `Fish_bypass_ESpeech` showed ESpeech cleans a reference).
- **0A** failed `continuity_delta = -0.167` because the reference was a different person. Here the reference is the
  hero's timbre with the donor's delivery.
- **0C-1** (69%, muffled) stacked 3 synthetic hops from English. Here it is 2 hops starting from live studio Russian
  speech (donor -> Seed-VC -> ESpeech), no cross-lingual hop.

### Environment (isolated, temporary)

```
git clone https://github.com/Plachtaa/seed-vc ~/subs_voiceover_shared/tmp_seedvc/repo   # (new) pin a commit, record it
cd ~/subs_voiceover_shared/tmp_seedvc/repo && git checkout <pinned-sha>
uv venv ~/subs_voiceover_shared/tmp_seedvc/env --python 3.10
uv pip install --python ~/subs_voiceover_shared/tmp_seedvc/env/bin/python -r requirements.txt
```

Seed-VC runs as a subprocess from the harness (like `f5_worker`), never imported into `subs_env`. Weights download
from Hugging Face on first use into the default cache. Record the pinned SHA and model ids in `report_0g.md`.
After the verdict: delete `~/subs_voiceover_shared/tmp_seedvc/` and the downloaded weights (tell the user first,
per the cleanup policy).

### Test matrix

Heroes (2 M / 2 F, three shows; all are in `scenes_selection.json`):

| hero | sex | show | 0D scenes reused as lines |
|---|---|---|---|
| `superman__S02_Perry_White` | M | Superman | `g04` (angry), `g05`, `g06` (whisper) + 1 line from 0A's set |
| `survivor__S13_Rick_Devens` | M | Survivor | `g16` (angry), `g17` (excited), `g18` (neutral) + 1 line from 0A's set |
| `tar__S03_Leslie` | F | TAR | `g08` (angry), `g10` (excited), `g11` (sad), `g12` (neutral) |
| `survivor__S04_Genevieve_Mushaluk` | F | Survivor | `g13`, `g14` (sad), `g15` (whisper) + 1 line from 0A's set |

(Lois `S03` and Lex `S01` stay as spares.) The "1 line from 0A's set" is the 0A `homograph_question` line
(`Т+ы т+очно закр+ыл зам+ок и пост+авил в+оду на ог+онь?`, `research/exp_m8_w0a_espeech.py:110`), so every
hero gets one homograph stress check. `tts_text` and `f5_duration` come from `prepare.json`; the 0A line uses 0A's
`line_duration` rule.

Matrix: 4 heroes x 3 emotions (`whisper`, `angry`, `sad`) x 2 converters x 4 lines = **96 ESpeech takes** (+ the
existing `M7_calm` takes as baseline; the 0A line needs 4 new `M7_calm` takes). Reference clips: 4 heroes x 3
emotions x 2 converters = 24 converted references (+ 2-3 donor clips per sex per emotion tried, best kept by the
reference checks below).

### Harness

`research/exp_m8_w0g_ref_factory.py` **(new)** -> `output/exp_m8_w0/w0g_ref_factory/` **(new)**:

```
subs_env/bin/python -m research.exp_m8_w0g_ref_factory \
    --selection output/exp_m8_w0/w0d_blind/scenes_selection.json \
    --donors-dir ~/subs_voiceover_shared/models/dialogs_ru_raw \
    --seedvc-python ~/subs_voiceover_shared/tmp_seedvc/env/bin/python \
    --out-dir output/exp_m8_w0/w0g_ref_factory \
    [--stop-after donors|convert|refcheck|espeech|score|pack] [--dry-run] [--force]
```

Stages: `donors.json` (pick clips per sex x emotion) -> `convert.json` (Seed-VC v1/v2 runs, one model load each) ->
`refcheck.json` (score converted refs: hero cos, arousal, CER on the donor transcript) -> `espeech.json` (one
`f5_worker` run for all 96 takes) -> `score.json` -> gate -> `blind_pack/` (only if the gate passes) ->
`report_0g.{json,md}`.

### Objective metrics and pre-registered GO gate (before any listening)

Per converter, over all takes of an emotion:

1. **Speaker identity:** resnet293-ft `cos_centroid` (hero centroid from `calm.json`) and `cos_M7` (vs the hero's
   `M7_calm` take of the same line) `>= 0.45` median (M7 itself sits at ~`0.49`), and the continuity delta vs M7
   clearly better than 0A's `-0.167` (target `>= -0.05`, the 0A gate).
2. **Emotion transfer:** on `angry`, arousal transfer `>= 40%` (same formula as 0A: `(out_emo - out_calm) /
   (ref_emo - ref_calm)`, audeering arousal; 0A reached `60.9%`); on `whisper`, a clear drop in voiced ratio and
   loudness vs M7 (as in 0F); on `sad`, lower arousal than M7 without CER loss (sanity only, M7 is already 92%).
3. **Clean Russian:** GigaAM-v3 CER `< 1.0%` median (whisper: warning up to `0.10`, listen), `0` stress errors on
   homographs (TeraAnaly), `0` acoustic defects, every take within `f5_duration` / `window_s`.

If no converter passes 1-3 on `angry` or `whisper`: stop, record, do not build the pack. If emotion passes but
identity fails: see Wave 0H.

### Blind listening gate (only if the objective gate passes)

Video-synced pack built like 0D (`stage_pack` machinery) on the scenes where the real emotion matches:
`whisper` (`g05`, `g06`, `g15`), `angry` (`g04`, `g08`, `g16`), `sad` sanity (`g11`, `g13`/`g14`), and neutral
controls `g12`, `g18` voiced with the hero's emotional reference to catch damage. Arms: `M7_calm`, best 0G
converter (both only if both passed), and for whisper scenes the best 0F arm if 0F passed.

Shipping bar (same as M8 pre-registration): `>= 60%` of emotional scenes won over `M7_calm`, `<= 15%` lost, zero
regression on neutral controls (the production option would apply the emotional reference only to tagged lines).

## 4. Phase 3 - Wave 0H (conditional escalation only): EmoSteer-TTS activation steering in ESpeech (~3-4 h)

Run **only if** Wave 0G produced real emotion (`>= 40%` arousal transfer on `angry`) but failed speaker continuity
(`cos < 0.45`, or the user rejected it by ear for timbre shift), **and** the user approves the extra half-day.

Idea (arXiv:2508.03543, EmoSteer-TTS): keep the hero's calm Russian reference untouched and push emotion inside the
model instead of through the reference.

1. Research-only copy of the inference loop in `research/exp_m8_w0h_steer.py` **(new)** running in `f5_env`;
   forward hooks on the F5-TTS / ESpeech DiT blocks `{1, 6, 11, 16, 21}` (check the block count of
   `ESpeech/ESpeech-TTS-1_RL-V2` first **(verify)**).
2. Steering vectors per emotion: `v = mean(activations | emotional ref) - mean(activations | neutral ref)` from paired
   Russian clips (the local `dialogs_*` / `book_*` / `rvoices_*` calm vs `.energetic` pairs in
   `models/espeech_donors`, plus Dialogs `angry`/`whispered`/`sad` vs neutral from 0F/0G downloads).
3. Inference: add `alpha * v` at the hooked blocks, sweep `alpha in {0.5, 1.0, 1.5, 2.0}`, same 4 heroes x lines as
   0G, same metrics and gate as 0G (identity should stay at M7 level because the reference is unchanged).
4. No change to `voiceover/f5_worker.py`; if it works, a production design is a separate, reviewed step.

## 5. Dead ends - do not re-test

| Approach | Why it is closed | Where recorded |
|---|---|---|
| Per-line Seed-VC / OpenVoice as the heard output | 20.11 blind: Seed-VC bad 8/12 (accent, lisping), OpenVoice good only 2/12; OpenVoiceV2 setup broken (29.11) | `docs/experiments.md` (own-voice accent rows) |
| Step-Audio-EditX | 0E: Russian garbled, CER `0.20–0.44` | `output/exp_m8_w0/w0e_step_editx/smoke/smoke_report.md` |
| Vevo / Vevo2 | no Russian in the Emilia training data | M8 research notes |
| Qwen3-Omni | 30B, no voice cloning | M8 research notes |
| MiMo-Audio / Kimi-Audio | no Russian | M8 research notes |
| CosyVoice3 | 8.11: 10% CER, 11 stress errors | `docs/experiments.md` |
| Chatterbox TTS | weak Russian | M8 research notes |
| Qwen3-TTS | M3: 62% | `docs/history.md` |
| RVC | needs training per hero | M8 research notes |
| IndexTTS -> X-Voice -> ESpeech (3 hops) | 0D 69%, muffled/echo/robotic | `results_decoded.md` |
| F0 curve stretched from the English original | cross-lingual prosody does not map; 0B pitch blow-ups | M8 research notes |
| High X-Voice `cfg_strength=3.2` on field screams | 0B: `+13..+15 st`, shrill | `output/exp_m8_w0/w0b/report_0b.md` |
| Full ESpeech fine-tune on Dialogs | only ~19 min of `angry` speech | M8 research notes |

## 6. Orchestrator handoff protocol for the new thread

1. **Role:** act as orchestrator. Keep scope, gates and verdicts in the main thread; delegate script writing to a
   coding sub-agent on **Claude Opus 5.5, medium effort** (`claudeAgent`, model `claude-opus-5-5`,
   `effort: "medium"`), giving it this file's section for the wave, the exact paths above, and the harness
   conventions. Review every diff before running it.
2. **Order:** Wave 0F -> report -> Wave 0G -> report -> ask the user before 0H. Do not start a wave's pack before its
   objective gate is written down in its report.
3. **No production changes** during research waves. If a wave passes and the user approves by ear, the production
   change is a separate task with a **dual cross-review** (Claude Opus 5.5 high + GPT-6.2 Sol high) before any
   commit. Commits/pushes only when the user asks.
4. **GPU:** one job at a time (check `nvidia-smi` first). Any GPU run longer than ~5 min goes through
   `systemd-run --user` (with `PATH` set, see the long-jobs memory) and `output/STATUS.md` is updated with what runs,
   where its log is, and when it is expected to finish.
5. **Listening:** present each blind pack (`python -m ui.blind_listen <pack>`) to the user and wait for ratings;
   decode with the same approach as 0D (`results_decoded.md`). No production integration without the user's ear.
6. **Records:** after each wave, add a row to the M8 table in `docs/experiments.md`, update the M8 section of
   `docs/roadmap.md`, and note cleanup (temporary venvs, downloaded weights) with the user's OK.
7. **Costs:** all steps are local and free; no paid API calls are needed. If any is, ask first.
