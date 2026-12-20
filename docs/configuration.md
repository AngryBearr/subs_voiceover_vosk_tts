# Configuration Reference & Practical Recipes

**English** | [Русский](configuration.ru.md) · [README](../README.md) · [Browser UI Guide](ui_guide.md)

This guide explains every configuration file in the repository, how layers override one another, what every option in `stt_config.json` and `voiceover_config.json` does (with exact current defaults), and how to configure common workflows.

> **Quick rule of thumb:** Never edit `stt_config.json` directly for personal preferences. Put personal defaults in `stt_config.local.json`, per-season tweaks in the browser UI's `<results>/season_settings.json`, and secret API keys only in `.env`.

---

## Contents

1. [Configuration Files & Shared Storage](#1-configuration-files--shared-storage)
2. [How Configuration Layers Override Each Other](#2-how-configuration-layers-override-each-other)
3. [Built-in Presets (`presets`)](#3-built-in-presets-presets)
4. [Built-in Show Profiles (`shows` & `show`)](#4-built-in-show-profiles-shows--show)
5. [Complete Reference: `stt_config.json`](#5-complete-reference-stt_configjson)
   - [Paths, UI & Parallel Execution (`paths`, `ui`, `gpu`, `overlap_episodes`)](#51-paths-ui--parallel-execution)
   - [Speech Recognition & Multi-Audio MKV (`mode`, `modes`, `ocr`, `fill`)](#52-speech-recognition--multi-audio-mkv)
   - [Diarization & Speaker Identification (`diarizer`, `diarizer_options`, `speaker_refine`, `word_speakers`, `season_voices`, `nonpersons`, `cast`, `voice_bank`)](#53-diarization--speaker-identification)
   - [Existing Subtitles (`subtitles`)](#54-existing-subtitles)
   - [Acoustic Hygiene & Singing Filter (`acoustic`)](#55-acoustic-hygiene--singing-filter)
   - [Language Models & Subscription Routing (`llm`)](#56-language-models--subscription-routing)
   - [Translation, Gender, Dubbing & On-Screen Text (`translate`, `line_gender`, `dub`, `on_screen`, `crowd`, `review`)](#57-translation-gender-dubbing--on-screen-text)
   - [Voice-Over Engines, ESpeech Cloning & Zero-TeraTTS Donors (`voiceover`)](#58-voice-over-engines-espeech-cloning--zero-teratts-donors)
   - [Audio Mixing, Loudness, Widening & Video Compression (`mix`)](#59-audio-mixing-loudness-widening--video-compression)
6. [Complete Reference: `voiceover_config.json`](#6-complete-reference-voiceover_configjson)
7. [Practical Recipes](#7-practical-recipes)

---

## 1. Configuration Files & Shared Storage

Each file has one job. Mixing them up causes either lost settings or accidental secret leaks.

| File | Tracked in git? | Where it lives | Purpose |
|---|---|---|---|
| `stt_config.json` | Yes | Repo root | Shared defaults for `stt.run`: models, presets, show profiles, voice engines, mixing, and quality checks. |
| `stt_config.local.json` | No | `~/subs_voiceover_shared` (symlinked to repo root) | Your personal global defaults laid on top of `stt_config.json` (folders, preferred LLM, subscription routing, voice choices). The UI **«Настройки»** tab writes only values that differ from `stt_config.json` (keeping a `.bak` backup). |
| `<results>/season_settings.json` | No | Inside a season's results folder | Per-season settings created by the UI (**«Настройки»** → «Сохранять изменения в: настройки сезона») or `/dub-run`. Stores a full snapshot of the UI settings tab for that season only. |
| `voiceover_config.json` | Yes | Repo root | Low-level synthesis, audio trimming, timeline fitting (`policy`), cue grouping (`units`), text compression, verification, and export defaults. Used by `stt.run` (via `voiceover.config`) and standalone `voiceover.pipeline`. |
| `ui.local.json` | No | `~/subs_voiceover_shared` (symlinked to repo root) | Browser UI state: remembered seasons, active season, and custom global settings file path if changed from `stt_config.local.json`. |
| `.env` | No | `~/subs_voiceover_shared` (symlinked to repo root) | Secret API keys (`OPENROUTER_API_KEY`, optional `DEEPSEEK_API_KEY`). Never commit or paste keys into JSON files. (Hugging Face tokens are stored by `hf auth login`; OpenCode subscription login by `opencode auth login`.) |

### Shared folder layout (`~/subs_voiceover_shared`)

Large environments, downloaded models, outputs, and personal files are stored **once** in `~/subs_voiceover_shared` (override with `$SUBS_SHARED`) and symlinked into every git checkout or worktree by running:

```bash
bash scripts/link_shared.sh
```

Linked items: `subs_env`, `f5_env`, `diarizen_env`, `lava_env`, `xvoice_env`, `emo_det_env`, `stt_qwen_env`, `models`, `output`, `.env`, `stt_config.local.json`, `ui.local.json`. The script also adds them to `.git/info/exclude` so `git status` stays clean.

> **Important:** Do not copy these files or folders into a worktree. A setting saved inside a copy will not be visible in other checkouts, and missing symlinks (for example `lava_env` or `models/espeech_donors`) cause `stt.run` preflight (`stt/preflight.py`) to stop at startup instead of silently producing worse audio.

---

## 2. How Configuration Layers Override Each Other

Nested JSON dictionaries are **deep-merged** (`stt/config.py`): changing one key inside `mix` keeps all other keys in `mix` intact. Lists and scalars are replaced wholesale.

### Command-line order (`subs_env/bin/python -m stt.run`)

```text
1. stt_config.json                (repository defaults)
2. stt_config.local.json          (your personal global overrides)
3. --preset <name>                (presets.<name>.settings)
4. Show profile                   (shows.<name>.settings — auto-matched by video path or --show)
5. CLI flags                      (--mode, --engine, --out-root, --no-subtitles, --no-season-voices, --no-emotions)
```

> **Note:** `stt.run` on the command line does **not** automatically read `<results>/season_settings.json` (that file belongs to the browser UI and `/dub-run`). Inspect the exact resolved CLI config and which layer set every key without loading models:
>
> ```bash
> subs_env/bin/python -m stt.run --dump-config "/path/to/video.mkv" --preset main
> ```
>
> Sensitive credential fields are automatically redacted in `--dump-config` output.

### Browser UI (`bash scripts/run_ui.sh`) & `/dub-run` order

```text
1. stt_config.json                (repository defaults)
2. Global settings file           (stt_config.local.json, or custom .json chosen in «Настройки»)
3. <results>/season_settings.json (if it exists — overrides global for this season)
4. Selected preset                («Набор настроек» on «Обработка», or /dub-run)
5. «Обработка» form options       (engines, mode, model, subtitles, ducking, stress, refine, fast ESpeech, transport)
   + season folders               (written to <results>/.ui/config_<timestamp>.json)
6. Show profile                   (shows.<name>.settings — applied by stt.run per episode at runtime!)
```

> **Key gotcha with show profiles:** Because `stt.run` applies the show profile per episode *after* loading the UI job config, any key set by a matching show profile (such as `acoustic.audio_tagger: true` or `season_voices.enabled: false` in `anime`) overrides saved UI settings for that run.
>
> **Key gotcha with `season_settings.json`:** Once you save per-season settings, that file stores a **complete snapshot** of all «Настройки» tab fields. Future changes to your global `stt_config.local.json` will no longer affect that season until you remove its file (button **«Убрать настройки сезона (вернуть общие)»** or `ui.run_setup forget-season`).

### How `voiceover_config.json` fits in

`stt_config.json` points to `voiceover_config.json` via `voiceover.config`. The `voiceover.policy` block in `stt_config.json` (and any higher layer) is merged **on top of** `voiceover_config.json`'s `policy`. Presets in `stt_config.json` do **not** apply to standalone `uv run -m voiceover.pipeline`.

---

### Original-audio emotion detection (`emotions`)

Defaults: `{"enabled": true, "engines": ["f5"], "pclm_anger_verifier": true, "sad_rescue": true,
"min_duration_s": 1.5, "min_confidence": 0.5, "sad_rescue_min": 0.2, "seed": 0}`.
`min_duration_s` is the minimum clip duration in seconds; `min_confidence` is the detection confidence
threshold, and `sad_rescue_min` is the sad-rescue threshold. `seed` fixes the detector's random seed.
`pclm_anger_verifier` enables PCLM anger verification; `sad_rescue` enables the sad rescue path.

Detection writes `emotions.json` (`stt-emotions-v1`) in a configured engine's lane, before its pending `dub`
and before that lane starts video compression; parallel Vosk/TeraTTS lanes are not ordered against it. It does
not yet alter synthesis or invalidate existing dubbed archives. The UI shows it as «Эмоции» in logs and progress
without changing the nine-stage count.
`--no-emotions` wins over show settings; local `emotions.enabled: false` disables it persistently.
`fast`/`previous` override only `enabled: false`; `main`/`upload` inherit. Legacy configs without
the block are disabled. Preparation and runs ending at `translate` do not need the detector.

Shared `emo_det_env` uses Python 3.12 / torch 2.11 cu128; install with
`bash scripts/setup_envs.sh emo` (`requirements-emo-det.txt`). Preflight requires its interpreter
and, by default, `models/voxparadox/qwen2audio/modeling_qwen2audio.py`; setup pins VoxParadox to
`2fed89d6e082264e6b4e569d44bff8cfad0d626a`. Disabling `pclm_anger_verifier` removes only the code-asset
requirement. The four Hugging Face models (about 37 GB) download on the first run when not cached; set
`HF_HUB_OFFLINE=1` to keep runs offline (they must be cached then). `--season-voices-only` needs none of this.
Reading by cue (`for_cue` / `tts_for_cue`) requires valid timing and a matching speaker; use `get(index)` for an
index-only lookup. See [the pipeline guide](stt_local.md#emotions-in-the-original-audio-sttemotions) for the
Python API and standalone CLI reference.

## 3. Built-in Presets (`presets`)

Select via `--preset <name>` on the CLI or **«Набор настроек»** on the **«Обработка»** tab.

| Preset | Label in UI | What it changes over base/local config | When to use |
|---|---|---|---|
| `main` *(default)* | «Основной: лучшее качество, три озвучки» | Nothing (`{}`) — uses full defaults (`accurate`, `f5,teratts,vosk`, season voices, subtitles + online, Zero-TeraTTS donors, acoustic hygiene, all checks). | Normal production dubs. |
| `upload` | «Для облака: как основной, серия около 2 ГБ» | `mix.video.compress: true`, `mix.video.target_gb: 2.0` | Same quality as `main`, sized for cloud storage or sharing (~2 GB/ep instead of 4–7 GB). |
| `fast` | «Быстрый: только Whisper и Vosk, без проверок» | `mode: "fast"`, `season_voices.enabled: false`, `subtitles.online: false`, `voiceover.engine: "vosk"`, `ui.engines: ["vosk"]`, `stress_check / stress_proofread / listen_stress / speech_check: false` | Smoke-testing installation or getting a rough draft quickly and cheaply. Do not judge final speaker/stress quality from `fast`. |
| `previous` | «Прежний: без голосов сезона и субтитров, старая громкость» | Disables season voices, subtitles, the separate on-screen ASS track (`on_screen.track: false`), `fill`, `crowd` (`enabled: false`, `f5_native: false`), `split_mixed`, `resolve_gender_by_voice`, `preserve_non_speech`; sets `on_screen.voice: "hero"`, `dub.interjections: "dense"`, `f5.fallback: "teratts"`, old mix (`rest_duck_db: 3.0`, `voice_gain_db: 0.0`, `loudness_lufs: null`). | A/B comparison against pre-M6/M7 legacy behavior only. |

---

## 4. Built-in Show Profiles (`shows` & `show`)

Show profiles adapt recognition, speaker identity, subtitles, and mixing to different content genres.

- **Auto-matching:** `stt.run` matches the first profile key whose words appear in the video's file path (case-insensitive), unless the profile sets `"auto_match": false`.
- **Manual override:** Pass `--show <name>` (e.g., `--show anime`, `--show movie`, `--show "amazing race"`) or `--show none` to disable auto-matching.
- **Output isolation:** If a show profile is active and the video's stem or parent folder does not contain the show's name, output folders and season files are automatically prefixed (e.g., `anime.S01E01`) so two shows' `Season 1` never collide.

### Shipped profiles

| Profile key | Auto-match? | Key settings applied automatically | Notes |
|---|---|---|---|
| *(none / Survivor base)* | Default | `subtitles_first: false`, `source_lang: "en"`, `cast_scope: "season"`, `merge_identities: true`, `preserve_non_speech: true`, `skip_op_ed: false`, `cast_kind: "survivor"`, `card_kind: "single"`, `core_roles: ["contestant", "host"]` | Tuned and ear-tested standard for English reality TV. |
| `amazing race` | Yes (path contains `amazing race`) | `cast_kind: "teams"`, `card_kind: "team"`, `core_roles: ["racer", "team", "contestant", "host"]`; `voice_bank.identities: true`, `voice_bank.stitch: true`; `nonpersons.tribes: false`; custom `f5.standin_pool` (used if `fallback: "teratts"`). | Essential for The Amazing Race: team name cards and stitched clips yield ~1.5x more own voices. |
| `anime` | Yes (path contains `anime`; else use `--show anime`) | `subtitles_first: true`, `source_lang: "ja"`, `cast_scope: "show"`, `cast_kind: "anime"`, `core_roles: ["character", "main", "supporting"]`, `preserve_non_speech: true`, `skip_op_ed: true`; both `accurate` & `fast` use `whisper-large-v3` with `fuse: []`; `season_voices.enabled: false`; `line_gender.override: false`; `acoustic.audio_tagger: true`; `voice_bank.identities/stitch/merge_identities: false`; `nonpersons.tribes: false`; `voiceover.policy.lead_ms: 0`. | **Never** enable `speaker_refine.regroup_turns` on anime (it confuses characters). Only **Japanese** text subtitles are accepted (`lang="ja"`; English tracks/sidecars are ignored). |
| `movie` | **No** (`auto_match: false` — always pass `--show movie`) | `subtitles_first: true`, `cast_scope: "season"`, `cast_kind: "generic"`, `card_kind: "single"`, `core_roles: ["main", "supporting", "character"]`, `preserve_non_speech: true`; `season_voices.enabled: false`; `voice_bank.enabled/identities/stitch: false`; `nonpersons.tribes: false`; `mix.block_minutes: 15.0`. | Mixes 2–3 hour films in 15-minute blocks so RAM stays flat. |

### All `show` profile options (`stt/shows.py`)

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `show.subtitles_first` | `false` | When `true`, verified existing subtitles supply the transcript text and timing; speech recognition **still runs** even when subtitles are usable (to validate subtitle alignment and assign speakers), and falls back to ASR text if subtitles are missing or out of sync. | `true` for anime and movies with good official subtitles; `false` for reality TV where broadcast captions drop words or lag. |
| `show.source_lang` | `"en"` | ISO 639-1 language code of original speech (e.g., `"en"`, `"ja"`, `"fr"`). Controls: (1) **multi-audio MKV stream selection** — automatically picks the matching original audio track instead of blindly taking stream 0 (preferring main original tracks over commentary/dubs; falls back to stream 0 with a warning if tags are missing); (2) Whisper language; (3) subtitle search; (4) translation & proofreading prompts; (5) X-Voice/donor cross-lingual matching. | Set for non-English originals. Note: Cohere Transcribe and transcript fusion are English-only — `stt.run` stops at preflight if paired with non-`"en"` `source_lang`. |
| `show.cast_scope` | `"season"` | `"season"` writes `<season>.cast.json`; `"show"` shares one `<show>.cast.json` across all seasons. | `"show"` for multi-season anime or series with the same recurring cast. |
| `show.merge_identities` | `true` | Allows voice bank to merge two speaker entries with matching voice prints (`voice_bank.merge_identities` is an alias; if both are set they must match). | `false` for anime/cartoons where one voice actor voices multiple characters. |
| `show.preserve_non_speech` | `true` | **Universal SDH non-speech suppression** (enabled for every show). Pure sound descriptions like `[laughter]`, `(applause)`, `[DOOMSDAY ROARS]`, `♪ ... ♪` are marked `non_speech` and never voiced or turned into crowd shouts — the original sound stays untouched. Inline cues like `[WHISPERING] Are you sure?` are stripped from the spoken text. A line can still be rescued manually via `corrections.json`. | Set `false` only if you intentionally want sound descriptions read aloud (legacy `previous` behavior). |
| `show.skip_op_ed` | `false` | Skips voicing lines inside openings/endings without shifting timings. Accepts `false`, `true`, or an object `{"enabled": true, "intervals": [[start_s, end_s], ...], "chapters": true, "markers": true}`. | `true` for anime (set by profile) or shows with long recurring musical intros/outros. |
| `show.cast_kind` | `"survivor"` | `"survivor"` \| `"teams"` \| `"anime"` \| `"generic"` — controls how cast lookup prompts and Wikipedia parsing interpret cast lists. | Match your show genre when defining a custom profile. |
| `show.card_kind` | `"single"` | `"single"` \| `"team"` — how OCR reads on-screen name cards (one person vs. paired team). | `"team"` for duo-competition shows like The Amazing Race. |
| `show.core_roles` | `["contestant", "host"]` | Roles treated as core cast (eligible across all episodes in `season_voices` when `guests: "home"`). | Adjust for custom show profiles (e.g., `["main", "supporting", "character"]`). |

---

## 5. Complete Reference: `stt_config.json`

### 5.1 Paths, UI & Parallel Execution

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `paths.work` | `"output/stt"` | Root folder holding one working subfolder per episode (`--out-root` overrides). | Point to a large fast drive in `stt_config.local.json`. (In the UI, the season's results folder overrides all `paths`.) |
| `paths.season` | `null` | Folder for season-wide files (`*.glossary.json`, `*.cast.json`, `*.voices.json`, `*.references/`, `*.stress.json`). `null` uses `paths.work`. | Set if you keep episode work folders and season files separate on the CLI. |
| `paths.finished` | `null` | Root folder where finished `*.ru.mkv` videos are placed. `null` leaves them inside each episode's work folder. | Point to your media/delivery folder in `stt_config.local.json`. |
| `paths.finished_folder` | `"STT_{season}"` | Subfolder name pattern inside `paths.finished` (`{season}` is replaced by the source folder name). | Change if you prefer a different naming convention. |
| `ui.engines` | `["vosk", "teratts", "f5"]` | Engines pre-ticked on the UI **«Обработка»** tab. | Reduce to `["f5"]` or `["teratts", "vosk"]` if you never need all three tracks. |
| `ui.llm_transport_choice` | *(unset / `false`)* | Personal flag in `stt_config.local.json`: when `true`, shows the **«Запросы к модели»** radio (`Подписка (opencode)` vs `API OpenRouter`) on the **«Обработка»** tab. | Set `true` in `stt_config.local.json` if you use subscription routing and want a per-launch OpenRouter switch in the UI. |
| `gpu.parallel` | `"auto"` | Controls overlapping GPU jobs (OCR alongside ASR/diarization, mixing alongside next TTS engine, video compression alongside TTS). `"auto"` checks free VRAM via `nvidia-smi` (requiring task peak + 1.5 GB margin); `"on"` always overlaps; `"off"` runs strictly sequentially. | Set `"off"` if you experience CUDA out-of-memory errors; `"on"` only on ≥16 GB GPUs. |
| `overlap_episodes` | `true` | Translates the next episode (network LLM, zero GPU) while the current episode is being voiced on GPU (~4 min saved per episode in multi-episode runs). | Set `false` only when debugging single-episode logs or reducing concurrent disk/CPU load. |

### 5.2 Speech Recognition & Multi-Audio MKV

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `mode` | `"accurate"` | Active recognition mode (key in `modes`): `"accurate"` or `"fast"`. | `"fast"` for quick tests or non-English shows if not using a show profile. |
| `modes.fast` | `{"asr": "whisper-large-v3", "fuse": []}` | Single-pass Whisper Large v3 transcription (works for any language). | Default fast mode. |
| `modes.accurate` | `{"asr": "cohere-transcribe", "fuse": ["whisper-large-v3"]}` | Runs Cohere Transcribe + Whisper Large v3 and fuses both transcripts with an LLM, then force-aligns words. Significantly fewer missed/garbled words on noisy English reality TV. | English only (`show.source_lang: "en"`). For non-English shows, set `asr: "whisper-large-v3"` and `fuse: []` (done automatically by `anime`). |
| `ocr.enabled` | `true` | Scans video frames for burned-in captions, name cards, and place titles (EasyOCR). Feeds speaker naming and builds the Russian on-screen subtitle track. | Set `false` for content without useful burned-in text (e.g., clean anime/movies) to save ~5–7 min GPU time per episode. |
| `ocr.fps` | `2.0` | Video frames scanned per second for OCR. | Lower to `1.0` if OCR is too slow on long episodes; `2.0` catches brief name cards reliably. |
| `fill.enabled` | `true` | Second-pass speech recovery: finds audio stretches with speech activity where the first pass heard nothing (e.g., shouts under music/crowd noise), pulls missing lines/edge words from synced subtitles, and re-listens to remaining gaps with Whisper. | Leave `true` for reality TV; disable (`false`) for legacy comparison (`previous`). |
| `fill.model` | `"whisper-large-v3"` | ASR model used for the fill pass. | Keep default. |
| `fill.min_s` | `1.0` | Minimum empty speech gap (seconds) to inspect in the fill pass. | Raise to `1.5`–`2.0` to ignore very short missed bursts. |
| `fill.min_score` | `0.7` | Minimum speech-activity confidence score for triggering a fill segment. | Raise if fill hallucinates words over pure music. |
| `fill.subtitles` | `true` | Allows the fill pass to pull missed full lines from synced existing subtitles. | Leave `true` when subtitles are accurate. |
| `fill.edges` | `true` | Restores clipped first/last words of partially heard lines from synced existing subtitles. | Leave `true`. |
| `fill.voice` | `"speaker"` | Voice assigned to recovered fill lines: `"speaker"` (the line's assigned speaker) or `"neutral"` (track's neutral voice). | Switch to `"neutral"` if recovered shouts frequently get attributed to the wrong contestant. |

### 5.3 Diarization & Speaker Identification

**Diarization** is the process of splitting an audio track into segments answering *"who spoke when?"*.

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `diarizer` | `"diarizen-v2"` | Diarization model: `"diarizen-v2"` (uses `diarizen_env`, more accurate) or `"pyannote-community-1"` (runs in `subs_env`). | Use `"pyannote-community-1"` only if `diarizen_env` is not installed. |
| `diarizer_options.median_filter` | `true` | Smooths brief diarization flicker frames. | Keep `true`. |
| `diarizer_options.exclusive` | `true` | Uses the exclusive speaker layer (one dominant speaker per instant during overlap) to prevent chaotic overlap switches. | Keep `true`. |
| `diarizer_options.ahc_threshold` | `0.5` | Agglomerative clustering threshold for grouping turns into speakers. | Lower (e.g., `0.45`) if distinct people are merged together; raise (`0.55`) if one person splits into too many speakers. |
| `speaker_refine.model` | `"resnet293"` | Voice-print (embedding) model used to compare each turn against episode speakers and move misassigned turns (`"none"` disables). | Set `"none"` only for debugging or speed. |
| `speaker_refine.margin` | `0.1` | Minimum cosine similarity advantage required to reassign a turn to another speaker. | Raise slightly (`0.15`) to be more conservative. |
| `speaker_refine.regroup_turns` | `false` | **M6 speaker turn regrouping:** rebuilds speaker clusters with cannot-link constraints between clearly distinct voices. Improved speaker purity on 10/10 measured Survivor episodes. | **Optional `true` for reality TV** (Survivor, The Amazing Race). **Keep `false` for anime** — it confuses characters there. |
| `word_speakers.enabled` | `true` | Runs word-level Viterbi re-labeling (`stt/boundaries.py`): computes 1-second voice prints around each word and finds the most likely speaker sequence, fixing mid-line speaker-switch boundaries. | Keep `true` for multi-speaker dialogue. |
| `word_speakers.model` | `"resnet293-ft+mect-b2-vb2"` | Embedding model for word-level speaker embeddings (cached in `words.emb.<model>.npz` and shared with `season_voices`). Accepts single models (`resnet293`, `resnet293-ft`, `samresnet100`, optional non-commercial `mect-b2-vb2`) or `+`-joined ensembles (`resnet293-ft+mect-b2-vb2`, `resnet293-ft+samresnet100`). On a machine without some weights, missing components drop cleanly (`resnet293-ft+mect-b2-vb2` → `resnet293-ft` or `mect-b2-vb2` → `resnet293`; the final `resnet293` still uses its Hugging Face cache or downloads from the Hub). Presets `fast`/`previous` and shows `anime`/`movie` keep `"resnet293"`. | Keep default, or switch to `"resnet293-ft+samresnet100"` for an auto-downloadable zero-ShareAlike ensemble. |
| `word_speakers.switch_penalty` | `0.3` | Penalty for switching speakers between adjacent words (higher = fewer rapid jumps). | Tune only if switches are too jittery or too sticky. |
| `word_speakers.prior` | `0.0` | Prior bonus for keeping the diarizer's original speaker assignment. | Keep default. |
| `word_speakers.change_prior` | `0.15` | Bonus applied at points where the diarizer already predicted a speaker change. | Keep default. |
| `word_speakers.window_s` | `1.0` | Audio window length (seconds) centered on each word for embedding extraction. | Keep `1.0`. |
| `word_speakers.passes` | `1` | Number of Viterbi re-labeling passes. | Keep `1`. |
| `season_voices.enabled` | `true` | Builds season-wide voice prints for every named person across all prepared episodes, then re-assigns words over the whole season's cast (`stt/season_voices.py`). No LLM needed. | `true` for multi-episode reality TV; `false` for anime and movies (set automatically by their profiles). |
| `season_voices.model` | `"resnet293-ft+mect-b2-vb2"` | Speaker embedding model (shares `words.emb.<model>.npz` with `word_speakers`). `resnet293-ft` is ResNet293 fine-tuned on 334 Survivor speakers (115 MB, downloaded via `--download-voice-model` or UI checkbox); `mect-b2-vb2` is optional non-commercial AntSpeaker MECT-B2 (`CC-BY-NC-SA-4.0`, installed under `models/speaker/mect-b2-vb2/`). Also supports `samresnet100` (auto-downloaded via HF) and `+`-joined ensembles. Missing components drop cleanly (`resnet293-ft+mect-b2-vb2` → `resnet293-ft` or `mect-b2-vb2` → `resnet293`; the final `resnet293` still uses its Hugging Face cache or downloads from the Hub). | Keep default, or use `"resnet293-ft+samresnet100"` if you want auto-downloaded weights without ShareAlike. |
| `season_voices.min_words` | `20` | Minimum named words a person needs across the season to get a season voice print. | Lower to `10`–`15` for very short episodes; keep `20` normally. |
| `season_voices.dissolve` | `"mixed"` | Controls dissolving unnamed clusters so their words redistribute to known season people: `"mixed"` dissolves unnamed clusters flagged as mixed; `"unnamed"` dissolves all unnamed clusters; `"none"` keeps all unnamed clusters. | Keep `"mixed"`. |
| `season_voices.dissolve_reject` | `0.45` | Cosine similarity floor: if a dissolved cluster has ≥5 words below this similarity to every known person, those stranger words stay in a residual state instead of being forced onto a wrong hero (`0` disables protection). | Keep `0.45`. |
| `season_voices.guests` | `"home"` | `"home"` restricts non-core people (relatives, doctors, cameos — anyone not in `show.core_roles`) to only the episodes where first-pass naming found them; `"everywhere"` lets them match any episode. | Keep `"home"` to prevent one-episode guests from stealing shouts all season. |
| `nonpersons.enabled` | `true` | Prevents non-person group labels (e.g., tribe names, "Crew", "Crowd") from becoming named people in the voice bank. | Keep `true`. |
| `nonpersons.tribes` | `true` | Automatically adds show tribe names to the non-person blocklist. | `true` for Survivor; `false` for non-tribe shows (handled by profiles). |
| `nonpersons.extra` | `[]` | Extra lowercase/exact non-person strings to block from becoming speakers. | Add recurring group labels (e.g., `["narrator", "announcer"]`) if a show needs it. |
| `cast.enabled` | `true` | Looks up the official cast list once per season (Wikipedia + LLM web search fallback) and saves `<season>.cast.json` so names, nicknames, and genders stay consistent. | Set `false` for private/home videos or obscure shows not on Wikipedia. |
| `voice_bank.enabled` | `true` | Maintains `<season>.voices.json` and `<season>.references/` to recognize characters across episodes and store ESpeech voice-cloning clips. | `true` for series; `false` for standalone movies (set by `movie` profile). |
| `voice_bank.identities` | `false` | Tracks distinct vocal identities even before/across naming. | Enabled automatically by `amazing race`; keep `false` elsewhere. |
| `voice_bank.stitch` | `false` | Allows stitching multiple clean speech fragments across episodes to assemble a **5–9 s** ESpeech reference clip (`SAMPLE_MIN_S`/`SAMPLE_MAX_S`) for people with short turns (manual clips cut in the UI target 6–10 s). | Enabled automatically by `amazing race`. Useful for any fast-cut reality show. |
| `voice_bank.merge_identities` | *(defaults to `show.merge_identities`, i.e. `true`)* | Whether voice bank may merge two named entries with identical voice prints. | `false` in `anime` (one voice actor can play multiple roles). |

### 5.4 Existing Subtitles

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `subtitles.enabled` | `true` | Searches for existing original-language subtitles in this order: `subtitles.folder` → embedded text tracks → beside video / `subs/` → `subtitles.base` → `subtitles.archive` (English-only) → online (English-only). Candidates are ranked by quality (**speaker labels > `>>` turn marks > plain text**, then by named-line/mark/cue count); the first source that yields speaker labels stops further search. Provides speaker labels (`SANDRA:`), `>>` turn-change hints, fill text, or transcript text/timing (when `show.subtitles_first: true`). | Set `false` (or `--no-subtitles`) if existing subtitles are broken or out of sync. |
| `subtitles.online` | `true` | Allows keyless online subtitle lookups (OpenSubtitles Stremio addon, then Gestdown) using `subtitles.imdb`. | Set `false` for offline runs. |
| `subtitles.imdb` | `{"amazing race": "tt0285335", "australia": null, "survivor": "tt0239195"}` | IMDb ID string or `{path_keyword: imdb_id_or_null}` map. First keyword matching the video path wins; `null` disables online search for that show. | Add your show's IMDb ID in `stt_config.local.json` (e.g., `{"my show": "tt1234567"}`). |
| `subtitles.folder` | `null` | Custom folder of `.srt`/`.ass`/`.vtt` files named with episode codes (`SxxEyy`); checked **first** in the search order above (if it contains speaker labels, no later sources are searched; if it has only `>>` or plain text, later sources may still be checked for a higher-ranked candidate). | Set per-season in UI **«Настройки»** when you downloaded clean SDH subtitles manually. |
| `subtitles.base` | `null` | Pre-curated subtitle database folder built by `stt.subtitle_base` (one best file per episode). | Set in `stt_config.local.json` if you maintain a local subtitle library. |
| `subtitles.archive` | `null` | Folder containing a `manifest.jsonl` subtitle archive. | Set if using an archived subtitle pack. |
| `subtitles.turn_bonus` | `0.3` | Reduces Viterbi speaker-switch penalty at `>>` turn-change marks from subtitles. | Keep default. |
| `subtitles.min_pinned` | `0.3` | Minimum fraction of subtitle words that must align cleanly with audio before trusting the subtitle file. | Lower slightly only for loosely synced subtitles; `0.3` avoids wrong-episode files. |
| `subtitles.short_hint_repair` | `false` | Experimental repair for very short subtitle speaker hints during `season_voices`. | Keep `false` unless testing subtitle hint edge cases. |

### 5.5 Acoustic Hygiene & Singing Filter

**Acoustic hygiene (M6)** inspects every speech segment locally (no LLM, no internet) and tags five properties: `band_limited_radio` (TV/phone/intercom audio), `reverb_proxy` (heavy room echo), `scream_cry` (shouting/crying/clipping), `speech_over_music`, and `singing_only`. Distorted clips are excluded when choosing ESpeech voice-cloning samples and guarded against false gender flips.

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `acoustic.enabled` | `true` | Runs local acoustic profiling (`acoustic.json`) so radio/echo/scream clips never pollute ESpeech voice clones or distort voice-based gender checks. | Keep `true`; disable only for A/B comparison. |
| `acoustic.audio_tagger` | `false` | Runs the neural AudioSet AST tagger (~5 s/episode) on suspicious segments to detect and drop pure singing segments while keeping speech over music (skipping OP/ED chapters/intervals is a separate option: `show.skip_op_ed`). | `true` for anime (enabled automatically by `anime` profile), musicals, or singing competitions. Keep `false` for Survivor. |
| `acoustic.tagger_model` | `"MIT/ast-finetuned-audioset-10-10-0.4593"` | Hugging Face model ID for the neural audio tagger. | Keep default. |

### 5.6 Language Models & Subscription Routing

Only **text** ever leaves your machine (transcripts, names, translations, stress checks). Audio and video stay 100% local.

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `llm.model` | `"openai/gpt-6-luna"` | Default LLM for transcript fusion, glossary, speaker naming, translation, and line shortening. | Switch to `"openai/gpt-6.1-sol"` in `stt_config.local.json` for noticeably better Russian phrasing & names (free via ChatGPT subscription, ~$1/ep via OpenRouter vs ~$0.21/ep for `luna`). |
| `llm.router` | `"openrouter"` | Paid API router (string or list, e.g., `"openrouter"`). Uses `OPENROUTER_API_KEY` from `.env`. | Keep `"openrouter"`. |
| `llm.opencode` | *(not in base; personal in `stt_config.local.json`)* | List of glob patterns (e.g., `["openai/*"]`) routed free through your ChatGPT subscription via OpenCode (`opencode auth login`). Models prefixed `opencode-go/*` route through OpenCode Go automatically. | Configure in `stt_config.local.json` for $0 subscription runs. |
| `llm.fallback` | `false` | When `false`, if the subscription is unavailable or hits its rate limit, `stt.run` **stops safely with exit code 75** without spending money. When `true`, it falls back to the paid `llm.router`. | Keep `false` to prevent accidental API charges. Approve paid runs explicitly per launch via `ui.run_setup launch --transport openrouter`, `/dub-run`, or the UI radio (`--transport` is not a flag of `stt.run`). |
| `llm.subscription_retry_s` | `600` *(code default in `utils/opencode_clean.py`)* | Seconds to retry transient subscription timeouts before giving up. | Adjust in `stt_config.local.json` if you want shorter/longer waits during outages. |
| `llm.subscription_fallback` | `{"openai/gpt-6.1-sol": "openai/gpt-6-luna"}` | Free in-subscription fallback map: if `sol` stalls, individual requests fall back to `luna` on the same subscription (still $0). | Keep default or clear `{}` if you strictly want `sol` only. |
| `llm.subscription_fallback_after_s` | `120` | Seconds to wait on the primary subscription model before trying `subscription_fallback`. | Lower to `60` for faster failover, or raise to `180` if you prefer waiting for `sol`. |
| `llm.stages` | `{stress, stress_screen, stress_proofread, translate_proofread, cast}` | Per-stage model overrides. Defaults: `stress` (3-model vote: `gpt-6.1-sol`, `claude-sonnet-5.5`, `gemini-4-argon`), `stress_screen` (`gpt-6-luna`), `stress_proofread` (`gpt-6.1-sol`), `translate_proofread` (`gpt-6.1-sol`), `cast` (list with `:online` fallbacks). | Override individual stages in `stt_config.local.json` (for example, routing voting models through `opencode-go/*`). |

### 5.7 Translation, Gender, Dubbing & On-Screen Text

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `translate.cps` | `14.0` | Target Russian characters per second when translating to fit original speech timing (used when `tts_profile` is `null`). | Lower to `12.5`–`13.0` if lines frequently come out too fast. |
| `translate.extend` | `0.6` | Extra slack (seconds) a translated line may borrow into following silence. | Keep `0.6`. |
| `translate.tts_profile` | `null` | `null` uses fixed `translate.cps` (14 chars/s). `"auto"` adapts translation length to the chosen engine's measured speech rate in `calibration.json` (syllables/s), reducing rushed or truncated lines. | Set `"auto"` when re-translating or voicing seasons that already have a `calibration.json` measurement. |
| `translate.parallel` | `4` | Concurrent LLM translation requests. | Lower to `2` if hitting API rate limits; raise to `6` for faster OpenRouter runs. |
| `translate.proofread` | `true` | Runs a second-pass translation proofread (`llm.stages.translate_proofread`, default `sol`) to catch mistranslations and awkward Russian phrasing before synthesis. | Disable (`false`) only to save time/cost on drafts. |
| `line_gender.enabled` | `true` | Determines voice gender per line for speakers whose gender could not be established at the speaker level. | Keep `true`. |
| `line_gender.override` | `true` | Overrides a line's gender when both local voice classifiers strongly agree it belongs to the opposite sex (fixes misattributed lines; flagged lines appear in `review.json`). | `true` for reality TV; `false` for anime (set by profile — voice actors often voice opposite-sex characters). |
| `line_gender.voice_override` | `0.9` | Confidence threshold (0–1) required to trigger `line_gender.override`. | Raise to `0.95` for fewer overrides; keep `0.9` normally. |
| `dub.interjections` | `"overlap"` | How to handle short interjections (`"Yeah!"`, `"Go, go!"`, `"Wow"`): `"overlap"` voices standalone ones and moves overlapping ones to the `crowd` layer; `"dense"` also skips them in rapid exchanges; `"keep"` voices all in main track; `"all"` skips all. | Keep `"overlap"` (recommended). |
| `on_screen.voice` | `"text"` | How to handle lines that the show itself captions on screen (whispers, distant challenge shouts): `"text"` shows Russian text over the English caption and keeps original audio (recommended); `"neutral"` voices with track's neutral voice; `"hero"` voices with the hero's voice. | Keep `"text"` unless watching on a player that cannot display ASS subtitles. |
| `on_screen.neutral_gender` | `"male"` | Gender of the generic neutral voice (`"male"` \| `"female"`) used for unattributed `on_screen` / `fill` / `crowd` lines. | Personal preference. |
| `on_screen.track` | `true` | Builds a dedicated Russian subtitle track («Надписи на экране», enabled by default in players) placing Russian translations directly over English burned-in captions, name cards, and location titles. | Set `false` if you don't want translated on-screen graphics. |
| `on_screen.burn_in_when_compressing` | `false` | When video compression is enabled, permanently burns translated on-screen text into video pixels. | Keep `false` (soft ASS tracks can be toggled off); enable only for TVs/players that ignore MKV subtitle tracks. |
| `crowd.enabled` | `true` | Adds an ambient shout layer for short overlapping interjections dropped from the main voice-over track, mixed quieter without ducking the original. | Set `false` if you want overlapping shouts left in original English only. |
| `crowd.solo` | `true` | `true` voices every shout group (skipping quiet lone backchannels like "Yeah"/"Mm"); `false` voices only multi-speaker crowds/chants. | Keep `true`. |
| `crowd.voices` | `1` | Number of simultaneous voices for crowd shouts (`1` or up to `3` with slight offsets). | `1` is clearest; `3` for thicker group chants. |
| `crowd.gain_db` | `-3.0` | Volume offset (dB) of the crowd layer relative to the main dub. | Lower to `-6.0` if shouts feel too prominent. |
| `crowd.f5_native` | `true` | **M7 Zero-TeraTTS shouts:** renders the ESpeech (`f5`) track's crowd shouts with ESpeech donor voices instead of TeraTTS. Requires `models/espeech_donors`. | Keep `true` for a 100% ESpeech track; set `false` only if running without the donor library. |
| `review` | `true` | Generates `review.json` and `review.srt` listing suspicious lines (gender flips, voice-mismatch suspects) for the UI **«Проверка и правка реплик»** tab. | Keep `true` (fast, local). |

### 5.8 Voice-Over Engines, ESpeech Cloning & Zero-TeraTTS Donors

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `voiceover.config` | `"voiceover_config.json"` | Path to the base voiceover engine/timeline config file. | Keep default unless testing custom timeline solver weights. |
| `voiceover.engine` | `"f5,teratts,vosk"` | Comma-separated list of engines to run (`f5` = ESpeech cloned hero voices, `teratts` = 2-voice GPU + host, `vosk` = 2-voice CPU + host). Each adds an audio track to the final MKV. | Drop engines you don't use (e.g., `"f5"` or `"f5,vosk"`) to save time and file size. |
| `voiceover.parallel_cpu` | `true` | Runs CPU-based `vosk` concurrently alongside GPU engines (`f5`, `teratts`), keeping CPU threads capped (`VOICEOVER_CPU_THREADS`). | Set `false` only on low-CPU systems. |
| `voiceover.host_voice` | `"eng_m3+eng_m4"` | TeraTTS voice (or `+` blend) used exclusively for the show's host in `teratts` and `vosk` tracks (`null` uses the track's regular male voice). In `f5`, the host gets their own cloned voice. | Change or clear in UI **«Настройки»** with the **«▶ Послушать»** button. |
| `voiceover.engines.vosk.voices` | `{"female": 49, "male": 56}` | Speaker IDs (`0`–`56`) from `models/vosk-model-tts-ru-0.10-multi`. | Audition and pick by name in UI **«Настройки»**. |
| `voiceover.engines.teratts.voices` | `{"female": "ru_f1+ru_f2", "male": "ru_m5"}` | TeraTTS style names or 50/50 blends (`styleA+styleB`). | Audition in UI **«Настройки»**. |
| `voiceover.engines.teratts.device` | `"cuda"` | Device for TeraTTS (`"cuda"` \| `"cpu"`). | `"cpu"` only if debugging GPU memory. |
| `voiceover.engines.teratts.target_syl_per_sec` | `5.0` | Target speech rate (syllables/s) for TeraTTS synthesis. | Keep `5.0`. |
| `voiceover.engines.teratts.sample_rate` | `44100` | Output sample rate (Hz) for TeraTTS. | Keep `44100`. |
| `voiceover.engines.f5.voices` | `{"female": "auto", "male": "auto"}` | Base ESpeech gender voice mapping (`"auto"` resolves per-character clones/donors). | Keep `"auto"`. |
| `voiceover.engines.f5.fallback` | `"donor"` | **M7 Zero-TeraTTS fallback** for people without a usable personal clip (cameos, <1 s speech): `"donor"` matches a **voice twin** from 62 screened Russian studio voices in `models/espeech_donors` (0% TeraTTS); `"teratts"` uses TeraTTS voices; `"vosk"` clones a Vosk voice. | Keep `"donor"` for consistent ESpeech timbre. Switch to `"teratts"` only if you don't have `models/espeech_donors` (must also set `crowd.f5_native: false`). |
| `voiceover.engines.f5.donors_dir` | *(code default: `"models/espeech_donors"`)* | Path to the ESpeech donor library folder containing `donors_manifest.json` and clips (not in git; link from `~/subs_voiceover_shared` or build from curated studio clips via `subs_env/bin/python -m stt.donor_build --candidates-json <candidates.json> --out-dir models/espeech_donors`). | Set only if storing a custom donor library elsewhere. |
| `voiceover.engines.f5.standin_pool` | *(unset in base; set in `amazing race`)* | Lists of fallback stand-in voices per gender when `fallback: "teratts"` is active. | Leave to show profiles. |
| `voiceover.engines.f5.reference_language` | `"ru"` | `"ru"` converts each character's English reference clip into a clean **Russian reference sample** via X-Voice (`xvoice_env`, CC-BY-NC non-commercial weights), which ESpeech then clones (preferred in blind listening tests). `"en"` clones directly from the English clip. | Keep `"ru"` for best natural Russian prosody. To run without `xvoice_env` (and its CC-BY-NC weights), set **both** `reference_language: "en"` **and** `own_voice.enabled: false` — default `own_voice.enabled: true` independently requires `xvoice_env`. |
| `voiceover.engines.f5.own_voice.enabled` | `true` | Generates a per-episode own-voice Russian sample (via X-Voice) for speakers who lack a season voice-bank clip, from as little as `min_s` of clean speech in the episode. | Keep `true` so minor/single-episode speakers still sound like themselves. |
| `voiceover.engines.f5.own_voice.max_s` / `min_s` | `10.0` / `1.0` | Maximum and minimum clean speech duration (seconds) used to build an own-voice prompt. | Keep defaults (`1.0`–`10.0`). |
| `voiceover.engines.f5.own_voice.takes` | `6` | Number of X-Voice candidate takes generated per speaker; the best take passing GigaAM CER, speaker similarity, and audio-quality gates is kept. | Lower to `3`–`4` to save a little time; `6` gives reliably clean samples. |
| `voiceover.engines.f5.own_voice.split_mixed` | `true` | **M7 mixed-cluster splitting:** when a speaker cluster mixes multiple voices, splits it into sub-clusters (`Sxx@<ms>`) so each sub-speaker gets their own cloned voice instead of a single generic fallback. | Keep `true` (disabled in `previous`). |
| `voiceover.engines.f5.own_voice.demucs_recovery` | `true` *(code default in `stt/own_voice.py`)* | If a speaker's raw audio fails own-voice extraction due to background music/noise, automatically retries extraction on the Demucs-separated vocal stem. | Keep `true`. Set `false` only to avoid extra Demucs work on noisy episodes. |
| `voiceover.engines.f5.own_voice.min_similarity` | `0.35` *(code default in `stt/ru_samples.py`)* | Hard voice-similarity floor (`0.0`–`1.0`): X-Voice samples scoring below this against the speaker's clean voice print are rejected (falling back to a donor twin instead of sounding like a random stranger). | Keep `0.35`; raise slightly (`0.40`) for stricter voice-match gating. |
| `voiceover.engines.f5.resolve_gender_by_voice` | `true` | **M7 smart gender-flip resolution:** when `line_gender` flips a line to the opposite sex, compares the line's voice print against its own speaker and all known leads of the new gender — keeping the speaker's own voice on false flips (`own_retain`), reassigning to the true lead (`reassign`), or letting a donor twin handle the rest. (Automatically inactive on anime/non-English or when `line_gender.override: false`.) | Keep `true` for reality TV. |
| `voiceover.engines.f5.nfe` | `32` | ESpeech diffusion steps (`32` = best quality, ~29 min/64-min ep; `7` = ~2x faster, ~13 min/ep, nearly identical by ear and error rate). | Use `7` (or tick **«ESpeech: быстрый режим (7 шагов)»** in the UI) when short on time. |
| `voiceover.engines.f5.target_syl_per_sec` | `5.0` | Target speech rate for ESpeech. | Keep `5.0`. |
| `voiceover.engines.f5.rescue` | `true` | Re-synthesizes failed/glitched ESpeech takes with adjusted parameters before giving up. | Keep `true`. |
| `voiceover.engines.f5.rescue_fallback` | `false` | Optional second-stage fallback (`Misha24-10/F5-TTS_RUSSIAN` v2, CC-BY-NC-4.0 weights) loaded lazily at batch end **only** for rare lines that stay flagged after ESpeech's rescue ladder. Frees the primary ESpeech DiT before loading so peak VRAM stays flat, and replaces the ESpeech take only when it strictly improves the quality tier (clears text failure or lowers acoustic-defect tier, recorded as `rescue_step: "misha_v2"`). Does not change the cache identity (already-cached takes are kept as-is). Optional overrides: `rescue_fallback_attempts` (`3`), `rescue_fallback_model`, `rescue_fallback_checkpoint`, `rescue_fallback_vocab`. | Keep `false` by default; enable for personal/non-commercial runs when a few tough lines keep failing ESpeech. |
| `voiceover.engines.f5.sample_rate` | `24000` | Native ESpeech output sample rate (Hz). | Keep `24000`. |
| `voiceover.policy` | `{"base_syl_per_sec": 5.0, "target_lag_ms": 250, "weight_early": 5.0}` | Overlaid on `voiceover_config.json`'s `policy`: base speaking rate, preferred slight lag behind original speech start (250 ms — classic Russian voice-over feel so you hear the original voice enter), and penalty for speaking too early. | `anime` sets `lead_ms: 0`; adjust `target_lag_ms` if you want tighter/looser voice-over lag. |
| `voiceover.units.enabled` | `false` | Disables merging adjacent cues into multi-cue synthesis units during `stt.run` (so each line has an exact standalone take and clean per-line editing). | Keep `false` for `stt.run`. |
| `voiceover.normalization.keep_input_yo_homographs` | `true` | Preserves explicit `ё` from input text when disambiguating homographs (`все`/`всё`). | Keep `true`. |
| `voiceover.stress_check` | `true` | Sends ambiguous Russian words and names to a 3-LLM vote (`llm.stages.stress`) to fix stress marks before synthesis (~28 fixes/episode). | Disable only in `fast` drafts. |
| `voiceover.stress_proofread` | `true` | Full-episode stress proofread by `llm.stages.stress_proofread` (default `sol`) to catch even dictionary errors (e.g., `Само+а` → `Сам+оа`), confirmed by the voting models (~10 extra fixes/ep, +3 min). | Keep `true` for final dubs. |
| `voiceover.stress_proofread_passes` | `2` | Number of proofread passes over the episode. | Lower to `1` to save ~1.5 min/ep. |
| `voiceover.season_stress` | `true` | Saves agreed character/term stresses in `<season>.stress.json` so every name sounds identical across the whole season. | Keep `true`. |
| `voiceover.listen_stress` | `true` | Listens to synthesized takes of names and homographs and re-synthesizes takes pronounced with the wrong stress (~3 min/track, local). | Keep `true` for final dubs; disable to save time. |
| `voiceover.speech_check` | `true` | Recognizes every synthesized clip locally with GigaAM-v3 and re-synthesizes with new seeds if words were swallowed or garbled (~2 min/track; verified takes are cached by hash). | Keep `true` — prevents audible gibberish. |

### 5.9 Audio Mixing, Loudness, Widening & Video Compression

**LUFS** (Loudness Units relative to Full Scale) measures perceived loudness across an episode; `-16 LUFS` is a balanced streaming/YouTube-like loudness (closer to `0` is louder, e.g., `-14` is louder than `-20`).

| Option | Default | What it does | When to change it |
|---|---|---|---|
| `mix.duck` | `"voices"` | What gets turned down under Russian speech: `"voices"` separates original vocals from music/effects via Hybrid Demucs so music stays fuller; `"all"` lowers the entire original track equally. | Keep `"voices"` for best immersion; use `"all"` only if Demucs causes artifacts on unusual audio. |
| `mix.duck_db` | `12.0` | How much (dB) original **voices** (or whole audio if `duck: "all"`) are turned down during Russian lines. | Raise to `15`–`18` if original English speech bleeds through too loudly. |
| `mix.rest_duck_db` | `6.0` | How much (dB) separated **music and sound effects** are turned down during Russian lines. | Raise to `9`–`12` if music drowns out the dub; audition first in UI **«Звук и размер видео»**. |
| `mix.voice_gain_db` | `3.0` | Boost (dB) applied to the Russian voice-over before mixing. | Adjust by ear in UI **«Звук и размер видео»** (`-3` to `+12` dB). |
| `mix.match_dynamics` | `false` | **M6 dynamic volume matching:** adjusts dub loudness line-by-line to follow quiet whispers vs. loud shouts in the original. (Blind listening on Survivor found no audible difference in 8/8 scenes.) | Try `true` for movies with wide whisper-to-scream dynamic range; keep `false` for reality TV. |
| `mix.loudness_lufs` | `-16.0` | Target integrated loudness (LUFS) with a peak limiter (`null` disables loudness normalization). | Keep `-16.0` for consistent volume across episodes; `-18.0` or `-20.0` for quieter home-theater levels. |
| `mix.subtitles` | `true` | Muxes full Russian dialogue subtitles into the finished MKV (off by default in players, toggleable). | Set `false` if you only want audio tracks. |
| `mix.mux` | `true` | Produces the final `.mkv` container. | Set `false` only if you want `.m4a` audio tracks without remuxing video. |
| `mix.tracks` | `"combined"` | `"combined"` puts all rendered engines as switchable audio tracks in one `<name>.ru.mkv`; `"separate"` writes `<name>.ru.<engine>.mkv` per engine. | Use `"separate"` if your TV/media player handles multi-track MKVs poorly. |
| `mix.track_order` | `["f5", "teratts", "vosk"]` | Order of Russian audio tracks in a combined MKV; the first track becomes the player's default audio track. | Reorder if you want `teratts` or `vosk` to play by default. |
| `mix.track_titles` | `{f5, teratts, vosk}` | Human-readable Russian track labels displayed in media players. | Customize if desired. |
| `mix.keep_wav` | `false` | Keeps the uncompressed mixed WAV (~0.5 GB/episode) after AAC encoding. | Set `true` only if doing external mastering in a DAW. |
| `mix.keep_separation_cache` | `false` *(code default in `stt/episode_media.py`)* | Keeps the full Demucs vocal/accompaniment separation cache (~0.75 GB/hour of video). Without it, only a compact vocal stem (~30 MB/h) is kept for line review, and remixing after edits re-runs Demucs (~2–3 min). | Set `true` for movies or whenever you plan to edit lines and remix multiple times — remixing then takes seconds. |
| `mix.block_minutes` | `0` *(15.0 in `movie` profile)* | Mixes long videos in chunks of `N` minutes with overlap context so RAM usage stays bounded. `0` mixes in one pass. | Set `15.0` for 2–3 hour films (done automatically by `--show movie`). |
| `mix.widen.enabled` | `true` | Uses `lava_env` to widen narrowband/muffled cloned voices from older seasons (e.g., vintage low-bandwidth TV recordings). | Keep `true`; set `false` only if `lava_env` is not installed. |
| `mix.widen.engines` | `["f5"]` | Which engines receive bandwidth widening. | Keep `["f5"]`. |
| `mix.widen.max_band_hz` | `7600` | Frequency cutoff below which a track is considered narrowband and widened. | Keep `7600`. |
| `mix.video.compress` | `false` | Re-encodes video at the same resolution to hit `target_gb` (all audio & subtitle tracks preserved). | `true` (or `--preset upload`) to shrink 5–7 GB episodes down to ~2 GB. |
| `mix.video.target_gb` | `2.0` | Target total file size in decimal GB (`1 GB = 10^9 bytes`), accounting for all audio tracks. | `1.5`–`3.0` depending on episode length and desired sharpness. |
| `mix.video.codec` | `"hevc_nvenc"` | GPU video encoder (`"hevc_nvenc"` = H.265, smaller/sharper; `"h264_nvenc"` = H.264, universal compatibility). Falls back to CPU `libx265`/`libx264` if NVENC is unavailable. | Use `"h264_nvenc"` if an older TV/player cannot play H.265. |
| `mix.video.original_audio_kbps` | `160` | Audio bitrate (kbps) used when re-encoding original audio during compressed muxing. | Keep `160` (or `192` for music-heavy content). |

---

## 6. Complete Reference: `voiceover_config.json`

`voiceover_config.json` configures the synthesis engine, silence trimming, timeline-fitting solver, cue grouping, and standalone `voiceover.pipeline`. Most users never need to edit it directly because `stt_config.json` overrides the key settings (`voiceover.engines`, `voiceover.policy`, `voiceover.units`).

| Section / Key | Default | What it does |
|---|---|---|
| `engine.name` | `"vosk"` | Default engine for standalone `voiceover.pipeline`. |
| `engine.model_path` | `"models/vosk-model-tts-ru-0.10-multi"` | Local Vosk TTS model directory. |
| `engine.device` / `engine.voice` | `"cpu"` / `49` | Default standalone device and Vosk speaker ID. |
| `engine.normalization.*` | `enabled: true`, `norm_device: "cpu"`, `accent_device: "cpu"`, `batch_size: 10` | RUNorm + RUAccent settings for text normalization & stress placement. |
| `engine.trim.edge_*` | `edge_enabled: true`, `edge_dbfs: -40.0`, `edge_pad_ms: 30` | Trims leading/trailing silence from each synthesized clip, keeping 30 ms padding. |
| `engine.trim.pauses_*` | `pauses_enabled: true`, `silence_dbfs: -35.0`, `threshold_sec: 0.5`, `target_sec: 0.2` | Compresses internal pauses longer than 0.5 s down to 0.2 s so TTS pauses don't break timing. |
| `policy.lead_ms` / `lag_ms` / `gap_ms` | `360` / `500` / `150` | Maximum allowed early start (ms), late overflow (ms), and minimum gap between consecutive spoken lines (ms). (`anime` overrides `lead_ms` to `0`.) |
| `policy.base_syl_per_sec` / `comfort_syl_per_sec` / `ceiling_syl_per_sec` | `5.5` *(overridden to `5.0` by `stt_config.json`)* / `6.3` / `6.7` | Speaking rate thresholds (syllables/s): normal pace, comfortable speed-up limit, and hard ceiling above which lines are shortened. |
| `policy.min_speech_sec` / `grid_ms` / `tempo_step` | `0.6` / `10` / `0.02` | Minimum spoken duration, solver time grid (10 ms), and tempo adjustment step (2%). |
| `policy.weight_*` | `shift: 1.0`, `tempo: 20.0`, `tempo_over: 200.0`, `text: 100.0`, `collision: 1000.0`, `collision_fixed: 50.0` | Objective weights for the timeline solver: strongly avoids collisions (`1000`) and excessive speedup (`200`), prefers slight shifts (`1`) over rewriting text (`100`). |
| `units.*` | `enabled: true` *(overridden to `false` by `stt_config.json`)*, `max_gap_ms: 300`, `max_cues: 3`, `max_span_ms: 8000`, `scene_gap_ms: 1500` | Merges tightly spaced cues into larger synthesis units in standalone `voiceover.pipeline`. |
| `synthesis.workers` / `cache_dir` | `4` / `"output/tts_cache"` | CPU worker threads and shared hash-addressed cache of every synthesized line. |
| `llm.*` | `provider: "openrouter"`, `model: "openai/gpt-6-luna"`, `api_key_env: "OPENROUTER_API_KEY"`, `temperature: 0.0`, `max_tokens: 4096`, `cache_dir: "output/llm_cache"`, `reasoning: "default"` | LLM settings for standalone `voiceover.pipeline` shortening. |
| `compression.*` | `bands: ["easy", "medium", "hard"]`, `context_units: 2`, `prompt_version: "v2"`, `fit_slack_sec: 0.0`, `workers: 6` | How long lines are shortened to fit their timing window. |
| `verify.*` | `enabled: true`, `prompt_version: "v2"`, `workers: 6`, `llm: {openrouter, gpt-6-luna}` | LLM meaning verification after shortening long lines. |
| `export.*` | `loudness_db: -20.0`, `max_gain_db: 20.0`, `sample_rate: 22050` | Standalone timeline WAV export loudness normalization and sample rate. |

---

## 7. Practical Recipes

### Recipe 1: New Survivor season (best quality)

No show profile flag needed — Survivor is the base profile.

1. *(Optional reality-TV speaker boost — must be set **before** preparation:)* Add `{"speaker_refine": {"regroup_turns": true}}` to `stt_config.local.json` for CLI runs, or to `<results>/season_settings.json` when launching via the browser UI / `/dub-run`. Toggling `regroup_turns` *after* preparation does not invalidate cached transcription (if already prepared, re-run with `--force transcribe`).
2. Run **«Подготовить весь сезон»** (`--prepare`) across all episodes first so season voices are built from the whole cast at once (~8–10 min/ep):
   ```bash
   subs_env/bin/python -m stt.run "/path/to/Survivor_S49/*.mkv" --out-root "/path/to/STT_Survivor_S49" --prepare
   ```
3. Open the UI tab **«Кто это?»** to name any unnamed speaker groups before translation.
4. Launch full dubbing (all 3 engines, `main` preset):
   ```bash
   subs_env/bin/python -m stt.run "/path/to/Survivor_S49/*.mkv" --out-root "/path/to/STT_Survivor_S49"
   ```

### Recipe 2: The Amazing Race season

Put `"Amazing Race"` in the season folder name (auto-matched), or pass `--show "amazing race"`. Keep `subtitles.enabled: true` and `subtitles.online: true` — speaker names and `>>` marks in subtitles are critical for fast-cut team dialogues. Do **not** pass `--show none`, or you lose `voice_bank.identities` and `voice_bank.stitch` (~1.5x fewer own voices).

### Recipe 3: Japanese Anime (multi-audio MKV)

Put **Japanese text subtitles** (`.srt`/`.ass`/`.vtt` beside the video or in `subtitles.folder`, or an embedded `jpn` text track — image subtitles like PGS are skipped), then run with `--show anime` (auto-matched if `"anime"` is in the path):

> **Limitation:** The shipped `anime` profile sets `source_lang: "ja"`, so `stt/subtitles.py` searches with `lang="ja"` — embedded English subtitle tracks are excluded and English sidecar files are rejected. If no Japanese text subtitles are available, Whisper transcribes the Japanese audio directly.

```bash
subs_env/bin/python -m stt.run "/path/to/MyAnime/*.mkv" --show anime
```

What `--show anime` handles automatically:
- Picks the **Japanese (`ja`) audio stream** from multi-audio MKVs (even if an English dub is stream 0).
- Uses verified subtitles first (`subtitles_first: true`) and Whisper without English-only Cohere/fusion.
- Enables the AST singing filter (`acoustic.audio_tagger: true`) and skips OP/ED (`skip_op_ed: true`).
- Keeps different characters voiced by the same voice actor separate (`merge_identities: false`), disables `season_voices` and `line_gender.override`, and removes voice-over lead (`lead_ms: 0`).
- **Important:** Keep `speaker_refine.regroup_turns: false` for anime.

### Recipe 4: Single English Movie (2–3 hours)

Movies never auto-match — always pass `--show movie`:

```bash
# 1. Test a 5-minute piece first into a SEPARATE temporary --out-root (~10-15 min)
subs_env/bin/python -m stt.run "/path/to/Movie.mkv" --show movie --start 600 --duration 300 --out-root output/stt_preview

# 2. Full movie into its normal work folder (optionally with upload compression)
subs_env/bin/python -m stt.run "/path/to/Movie.mkv" --show movie --preset upload
```

> **Warning — always use a separate `--out-root` for `--start`/`--duration` previews:** Stage reuse in `stt/run.py` does **not** compare `start`/`duration`. If you run the full movie into the same work folder as the 5-minute test, it will silently reuse the 5-minute excerpt's cached stages instead of processing the whole film! (Either use a dedicated `--out-root` such as `output/stt_preview` or `/tmp/movie_preview`, or delete the preview folder before the full run.)

Recommended extras — put in `stt_config.local.json` for CLI `stt.run`, or in `<results>/season_settings.json` when using the browser UI / `/dub-run` (bare CLI `stt.run` does not read `season_settings.json`):
- `"mix": {"keep_separation_cache": true}` — keeps Demucs cache (~1.5 GB for a 2h movie) so remixing after line edits takes seconds.
- Optional `"mix": {"match_dynamics": true}` if the film has wide whisper-to-shout contrast.
- Never run `--prepare` for a single movie (there are no other episodes).

### Recipe 5: Low-VRAM GPU (8–12 GB)

Put this in `stt_config.local.json` to prevent out-of-memory errors and speed up ESpeech:

```json
{
  "gpu": {"parallel": "off"},
  "overlap_episodes": false,
  "voiceover": {
    "parallel_cpu": true,
    "engines": {"f5": {"nfe": 7}}
  }
}
```

### Recipe 6: $0 ChatGPT Subscription vs. Paid OpenRouter API

**Zero-cost subscription mode** in `stt_config.local.json` (requires `opencode auth login`):

```json
{
  "llm": {
    "model": "openai/gpt-6.1-sol",
    "opencode": ["openai/*"],
    "router": "openrouter",
    "fallback": false
  },
  "ui": {"llm_transport_choice": true}
}
```

- All `openai/*` stages run at $0 via OpenCode. If the subscription stalls or runs out of quota, the run stops safely (exit code 75) without spending a cent.
- **Cost vs. voting trade-off:** With `fallback: false` and only `openai/*` routed through OpenCode, paid Anthropic/Google models in `llm.stages.stress` (`claude-sonnet-5.5`, `gemini-4-argon`) and paid `:online` fallbacks in `llm.stages.cast` are automatically skipped with a warning (`stt/run_llm.py`). This preserves strict $0 spending at the trade-off of fewer voting models (single-model stress checks instead of a 3-model vote, and no paid web-search cast fallback).
- To pay via OpenRouter for a single launch when needed, use `ui.run_setup launch --transport openrouter` (or `/dub-run`) or select **«API OpenRouter»** on the **«Обработка»** tab (`--transport` is not a flag of `stt.run`; resuming a stopped/interrupted job automatically returns to subscription mode).

**Paid OpenRouter API mode** (put `OPENROUTER_API_KEY=...` in `.env`, omit `llm.opencode`):
- `openai/gpt-6-luna`: ~$0.21 per 64-min episode across all LLM stages.
- `openai/gpt-6.1-sol`: ~$1.00 per 64-min episode.

### Recipe 7: Strict Zero-TeraTTS vs. Legacy `previous`

- **Strict Zero-TeraTTS (default since M7):** Already active in `main` (`voiceover.engines.f5.fallback: "donor"`, `own_voice.split_mixed: true`, `own_voice.demucs_recovery: true`, `resolve_gender_by_voice: true`, `crowd.f5_native: true`). Requires `models/espeech_donors` (not committed to git): either link an existing shared folder (`~/subs_voiceover_shared` via `bash scripts/link_shared.sh`), or build your own pool from a curated set of Russian studio clips via `subs_env/bin/python -m stt.donor_build --candidates-json <candidates.json> --out-dir models/espeech_donors`.
- **Fresh install without the donor library:** Set `"voiceover": {"engines": {"f5": {"fallback": "teratts"}}}` and `"crowd": {"f5_native": false}` in `stt_config.local.json`, or use `--preset previous` for full legacy comparison.

### Recipe 8: Fixing Echo, Radio Distortion, or Mixed-Voice Speakers

Ensure these M6/M7 safeguards are active (all are `true` by default):

```json
{
  "acoustic": {"enabled": true},
  "voiceover": {
    "engines": {
      "f5": {
        "own_voice": {"enabled": true, "split_mixed": true, "demucs_recovery": true, "min_similarity": 0.35},
        "resolve_gender_by_voice": true
      }
    }
  }
}
```

If a specific hero still got a bad voice clip, replace it manually in the UI tab **«Голоса сезона»** (see [Browser UI Guide](ui_guide.md)).

### Recipe 9: Fast Re-Voicing After Editing Lines

After saving line edits in `<episode>/corrections.json` (via the UI **«Проверка и правка реплик»** tab or `stt.subtitle_edit`), simply run the exact same `stt.run` command again (or click **«Переозвучить изменённое»**):
- Unchanged lines are pulled straight from `output/tts_cache`.
- Pure timing shifts (`start`/`end` only) reuse existing WAV takes with **zero re-synthesis**.
- Speech check skips already-verified takes by hash.
- With `mix.keep_separation_cache: true`, final remixing takes seconds instead of re-running Demucs.
