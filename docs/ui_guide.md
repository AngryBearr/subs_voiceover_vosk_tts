# Browser UI, Line Editing & Troubleshooting Guide

**English** | [Русский](ui_guide.ru.md) · [README](../README.md) · [Configuration Reference](configuration.md)

The repository includes a complete Gradio web interface (`ui/dub_app.py`) that lets you run full seasons, manage cloned character voices, name unnamed speakers, inspect and fix individual lines with instant audio preview, tune loudness by ear, and compress finished videos — all without memorizing CLI flags. The UI text is in Russian; this guide quotes every Russian label verbatim so you can find each control immediately.

---

## Contents

1. [Launching the UI & Connecting a Season](#1-launching-the-ui--connecting-a-season)
2. [How UI Settings Map to Config Files](#2-how-ui-settings-map-to-config-files)
3. [Tab-by-Tab Walkthrough](#3-tab-by-tab-walkthrough)
   - [Season Bar & Status Strip (Always Visible)](#31-season-bar--status-strip-always-visible)
   - [Tab 1: «Обработка» (Processing)](#32-tab-1-обработка-processing)
   - [Tab 2: «Голоса сезона» (Season Voices)](#33-tab-2-голоса-сезона-season-voices)
   - [Tab 3: «Кто это?» (Who Is This?)](#34-tab-3-кто-это-who-is-this)
   - [Tab 4: «Проверка и правка реплик» (Line Review & Editing)](#35-tab-4-проверка-и-правка-реплик-line-review--editing)
   - [Tab 5: «Звук и размер видео» (Sound & Video Size)](#36-tab-5-звук-и-размер-видео-sound--video-size)
   - [Tab 6: «Настройки» (Settings)](#37-tab-6-настройки-settings)
   - [Tab 7: «Справка» (In-App Help)](#38-tab-7-справка-in-app-help)
4. [Deep Dive: Line Review, Voice Badges, Instant Preview & Subtitle Edit](#4-deep-dive-line-review-voice-badges-instant-preview--subtitle-edit)
5. [Interactive Setup with `/dub-run`](#5-interactive-setup-with-dub-run)
6. [Troubleshooting Matrix: Problem → Diagnosis → Fix](#6-troubleshooting-matrix-problem--diagnosis--fix)

---

## 1. Launching the UI & Connecting a Season

Start the browser UI from the repository root:

```bash
bash scripts/run_ui.sh                  # opens http://127.0.0.1:7861
PORT=7862 bash scripts/run_ui.sh        # custom port
```

*(Equivalent command: `subs_env/bin/python -m ui.dub_app --port 7861`.)*

### Connecting your first season

A **season** in the UI is a pair of folders:
1. **Original episodes folder** (`Папка с оригинальными сериями`) — where your `.mkv`/`.mp4` source videos live.
2. **Results folder** (`Папка результатов`) — holds everything the pipeline creates for that season: per-episode working folders, finished `*.ru.mkv` videos, season voice bank & reference clips, glossary, cast list, and optional `season_settings.json`.

Click **«＋ Новый сезон»** at the top of the page:
- Type a path or click **«📁 Выбрать…»** (opens the native desktop `zenity` dialog when a desktop session is available, or an inline folder browser on headless/SSH machines).
- The UI immediately counts videos found and suggests `STT_<source folder>` next to your original folder (you can change it).
- Click **«Сохранить сезон»** — creates the results folder if missing, saves the pair into `ui.local.json`, and activates that season across **every tab**.
- Seasons that already have an `STT_<season>` folder next to your configured paths are auto-discovered on first start.

---

## 2. How UI Settings Map to Config Files

| Where you save in UI | File written | Scope |
|---|---|---|
| Season list & active season | `ui.local.json` (symlinked from `~/subs_voiceover_shared`) | UI only — remembers seasons and custom global config path. |
| **«Настройки»** → «Сохранять изменения в: **общие настройки**» | `stt_config.local.json` (or custom `.json` chosen at top of tab; keeps `.bak` backup) | All UI seasons that do not have their own `season_settings.json`, plus CLI `stt.run` **only when using the default `stt_config.local.json`** (a custom `.json` path chosen in «Настройки» is ignored by bare CLI `stt.run`). Only differences from `stt_config.json` are written; personal keys like `llm.opencode` are preserved untouched. |
| **«Настройки»** → «Сохранять изменения в: **настройки сезона `<name>`**» | `<results>/season_settings.json` | That season only (UI & `/dub-run`). Writes a **full snapshot** of every «Настройки» field, so later global edits won't affect this season until you click **«Убрать настройки сезона (вернуть общие)»**. |
| Launching a job on **«Обработка»** | `<results>/.ui/config_<timestamp>.json` + `<results>/.ui/job_<timestamp>.log` + `output/ui_last_job.json` | Exact frozen config for that run (so **«▶ Продолжить»** resumes identically). |

Every tab displays a **`📂 ...`** status line right under its title explaining exactly which files that tab reads and writes.

---

## 3. Tab-by-Tab Walkthrough

### 3.1 Season Bar & Status Strip (Always Visible)

Pinned above all tabs:
- **«Сезон»** dropdown + **«＋ Новый сезон»** button — switches the active season globally for all tabs.
- **Settings-copy prompt:** If you switch from a season that has custom `season_settings.json` to a season without one, a prompt asks whether to copy the previous season's settings (**«Настройки сезона `<prev>`»**) or use **«Общие настройки»**.
- **Status strip** (`⏳ Идёт: …`, `✅ Готово`, or `❌ Не получилось`) + **«Остановить»** button — tracks the single active background task (processing, voice clip rebuild, re-voicing, remix, or video compression). Only one heavy GPU task runs at a time; clicking another long action tells you what is already running.

### 3.2 Tab 1: «Обработка» (Processing)

Main control room for launching, monitoring, stopping, and resuming runs:

- **Episode selector:** **«Обновить список серий»**, **«Выбрать все»**, **«Снять выбор»**, checkboxes for every video, and the live **«Серии сезона: состояние»** table (`Серия`, `Состояние`, `Субтитры`, `Готовое видео`). The **«Субтитры»** column shows what was found (names, turn marks, or text only) and where it came from (custom folder, embedded, beside video, database, archive, or online).
- **Preset & launch options:**
  - **«Набор настроек»** (`main` / `upload` / `fast` / `previous`) — updates the quick checkboxes below.
  - **«Озвучка»** (`Vosk`, `TeraTTS`, `ESpeech (голоса героев)`), **«Распознавание»** (`Точный` / `Быстрый`), **«Языковая модель»** (`luna` / `Sol`), optional **«Запросы к модели»** (`Подписка (opencode)` / `API OpenRouter` — visible when `ui.llm_transport_choice: true` in `stt_config.local.json`).
  - Quick toggles: **«Вшить субтитры»**, **«Приглушать только голоса (музыку оставить)»**, **«Проверять ударения»**, **«Уточнять спикеров по голосу»**, **«ESpeech: быстрый режим (7 шагов)»**, plus a one-time checkbox **«Скачать дообученную модель голосов перед обработкой (115 МБ, один раз)»** if `resnet293-ft` is not yet downloaded.
- **«Пробный отрывок (быстро проверить настройки)»** accordion: tick **«Только отрывок (в папку `_проба`)»**, set **«С минуты»** (default 10) and **«Минут»** (default 2) to test settings quickly without touching season files.
- **Action buttons:**
  - **«Начать»** — processes the checked episodes end to end.
  - **«Подготовить весь сезон»** — runs `--prepare` on **all** episodes in the folder (speech recognition, OCR, diarization, naming, season voices; no translation or TTS, ~8–10 min/ep). Doing this first yields cleaner season voices, unlocks the **«Кто это?»** tab before translation, and shaves ~15 min off each episode's later dubbing.
  - **«▶ Продолжить»** — resumes only **interrupted (`прервано`)** or **stopped (`остановлено`)** jobs (`output/ui_last_job.json`) with the exact same episodes, engines, and frozen config, skipping finished stages and reusing cached TTS takes and LLM answers (even after closing the browser or rebooting). Automatically returns to subscription mode if the previous launch was a one-off paid OpenRouter run. *(Not available after ordinary failures / `ошибка (код …)`, and does not pick up edited settings — in those cases click **«Начать»**, which still reuses completed stages and caches.)*
  - **«Остановить»** — cleanly terminates the active job while preserving all completed stages and takes.
- **Live telemetry:** plain-Russian status summary, **«Ход обработки по этапам»** table, **«Контрольные точки»** (shows what is already safely saved and what work would be lost if stopped right now), **«Ход работы»** readable event log, **«Готовые файлы»** table, and collapsed **«Подробный лог»** raw stdout/stderr.

### 3.3 Tab 2: «Голоса сезона» (Season Voices)

Manages the voice-cloning reference clips that ESpeech uses for every named person in the season (stored in `<results>/<Season>.voices.json` and `<results>/<Season>.references/`).

- **Re-voice banner:** Whenever you change any character's voice clip after episodes were already dubbed with ESpeech, a banner appears listing whose clips changed with a one-click **«Переозвучить ESpeech (N серий)»** button. Only lines spoken by those changed people are re-synthesized; everyone else comes straight from cache.
- **«Люди сезона» table:** People **without a clip (`❌ нет`)** are sorted to the top (by speaking time) so you see problems immediately, followed by all remaining people (`✅ найден сам` and `✋ указан вручную` together, sorted by speaking time `Речи, мин`). The **«Подробно»** column shows the episode/timestamp/similarity of a found clip, or the exact reason no clip was found.
- **Person card** (click any row or pick from **«Человек»**):
  - Play **«Образец сейчас»** and read **«Текст образца»**.
  - **«Найти другой автоматически»** — rejects the current auto clip and searches for the next-best clean clip in the background.
  - **«Вернуть автоматический выбор»** — removes a manual clip override so automatic selection resumes.
- **«✋ Указать отрывок вручную»** accordion (safe manual voice-clip override):
  1. Find a moment in your video player where the person speaks alone (e.g., an interview/confessional).
  2. Pick the **«Серия»** and enter one or more time ranges in **«Отрывки»** (one per line, e.g., `12:30-12:41` or `1:02:05-1:02:14`). Pick **«Пол»** if the person's gender is unknown.
  3. Click **«Вырезать и послушать»** — cuts the segment, removes background music, trims to 6–10 s of speech, recognizes the text, and shows duration, cross-episode voice similarity, and any acoustic warnings (~15 s on GPU; runs safely on CPU in ~1 min if another GPU job is running).
  4. Listen to **«Вырезанный образец»**, fix any typo in **«Текст отрывка»**, and click **«Сохранить как образец `<Name>`»**. Automatic searches will never overwrite a manual clip.
- **«Весь сезон» bulk actions:**
  - **«Пересобрать все образцы»** — re-searches best automatic clips for everyone (never touches `✋` manual clips).
  - **«Уточнить, кто говорит»** — recalculates season voices across all prepared episodes (`--season-voices-only`; already translated episodes stay untouched).
  - **«Проверить имена»** & **«Записать исправления имён»** — compares voice prints across episodes to spot one person accidentally named differently in different episodes, writing fixes to each episode's `speakers.override.json`.

### 3.4 Tab 3: «Кто это?» (Who Is This?)

Best used **after «Подготовить весь сезон» and before translation**. Shows speaker clusters that the pipeline could not name automatically (which would otherwise speak in a generic/donor voice).

- Filter by **«Серии (фильтр)»** or leave empty for the whole season, then pick a **«Группа без имени»**.
- Read the group card (line count, duration, detected gender, pipeline's role guess) and play up to several short audio **«Отрывок 1..N»** clips with transcripts.
- Pick the person under **«Кто это»** from the season cast list — or choose **«Несколько человек (смешанная группа)»** if multiple voices are mixed in that cluster, or **«Не знаю / пропустить»** — optionally override **«Пол голоса»**, and click **«Сохранить»**.
- Answers are written to `<episode>/speakers.override.json`. For untranslated episodes they apply automatically on the next run; for already translated/voiced episodes, the tab prints the exact `--force speakers` terminal command needed to rebuild with the new name.

### 3.5 Tab 4: «Проверка и правка реплик» (Line Review & Editing)

Inspect and fix individual Russian lines without re-voicing the whole episode. See [Section 4](#4-deep-dive-line-review-voice-badges-instant-preview--subtitle-edit) for a full deep dive.

### 3.6 Tab 5: «Звук и размер видео» (Sound & Video Size)

Tune mixing levels by ear on a 45-second excerpt before remixing the full episode:

- **«Громкость голосов»:** Pick a **«Серия (с готовой озвучкой)»** and **«Озвучка»** engine, click **«Найти самое громкое место»** (automatically finds the hardest spot where speech competes with the loudest original music/noise), adjust sliders (**«Голоса громче, дБ»**, **«Музыка и шум под голосом тише, дБ»**, **«Голоса оригинала под озвучкой тише, дБ»**, **«Общая громкость, LUFS»**), and click **«Послушать»** (~20 s). Compare **«С этими настройками»** (left) side-by-side with **«Как сейчас в серии»** (right).
- **«Сжатие видео»:** Toggle **«Сжимать видео при сборке серии»**, target **«Размер серии, ГБ»** (`0.8`–`6.0`), and **«Кодек»** (`H.265` / `H.264`).
- **«Сохранить настройки»** writes the sliders to `season_settings.json` (if the season has one) or global settings. **«Пересвести эту серию»** remixes the episode with the saved levels (`--force mix`) without re-synthesizing any speech.
- **«Сжать готовое видео»:** Pick an existing `*.ru.mkv` (or type a path) and click **«Пробный кусок 60 с»** (writes `<name>.sample.mkv` from minute 10 to judge visual quality) or **«Сжать»** (writes `<name>.small.mkv`; original is never modified).

### 3.7 Tab 6: «Настройки» (Settings)

Edits every common parameter of `stt_config.json`, grouped into **Запуск**, **Субтитры**, **Распознавание**, **Языковые модели**, **Озвучка**, and **Сведение**:

- **Global settings file selector** at the top (`stt_config.local.json` by default; pick or create another `.json` file).
- **«Сохранять изменения в»** radio: choose between **«общие настройки»** and **«настройки сезона `<name>`»**.
- **Voice auditioning:** Every Vosk voice dropdown shows `<id> · <Name> (жен./муж.)`, every TeraTTS dropdown accepts single voices or `+` blends (`ru_f1+ru_f2`), and each has a **«▶ Послушать»** button that synthesizes and plays a sample phrase on CPU (cached in `output/voice_previews/`).
- **Buttons:** **«Сохранить»**, **«Сбросить к стандартным»**, and **«Убрать настройки сезона (вернуть общие)»** (visible when the season has its own `season_settings.json`).
- **«Кэш озвучки»** at the bottom: **«Сколько освободится»** scans `output/tts_cache` for orphaned clips not needed by any episode (keeping clips from the last 3 days), and **«Очистить кэш озвучки»** deletes only those unused files.

### 3.8 Tab 7: «Справка» (In-App Help)

Displays `ui/help.md` — a concise Russian step-by-step reference inside the app.

---

## 4. Deep Dive: Line Review, Voice Badges, Instant Preview & Subtitle Edit

Open tab **«Проверка и правка реплик»** after an episode has been translated/voiced.

### Filtering & opening a line

- **«Показать»** filter:
  - **«Для проверки»** *(default)* — lines flagged in `review.json` (voice-gender mismatches, voice-similarity suspects, and automatic `line_gender` overrides).
  - **«Все реплики»** — entire episode.
  - **«С правками»** — lines currently modified in `corrections.json`.
  - **«Не влезают по времени»** — lines whose syllable rate exceeds the timing ceiling (`не влезет`).
- **«Поиск по тексту или имени»** searches Russian text, English text, and speaker name.
- Click any row to load: original audio (**«Оригинал»**), current dubbed take (**«Озвучка сейчас»**), English & Russian text, why it was flagged (**«Подозрение»**), and its **voice assignment badge**.

### Understanding `voice_assignment` badges

Below the line text (and in the hint), the UI shows exactly where the line's voice came from in the dubbing script (`dub.ru.<engine>.json`), e.g., `Голос (ESpeech): **подкластер** (S23@612340)`:

| Internal `kind` | Badge in UI | What it means in practice |
|---|---|---|
| `bank` | **банк** `(Name)` | Cloned from the character's season voice-bank reference clip (managed in «Голоса сезона»). |
| `own` | **свой клон** `(Sxx)` | Cloned from a per-episode X-Voice Russian sample made from this speaker's own speech in this episode. |
| `subcluster` | **подкластер** `(Sxx@ms)` | Cloned from a sub-speaker after `own_voice.split_mixed` split a mixed cluster into distinct voices. |
| `reassign` | **герой: `<Name>`** *(short: `герой (переназнач.)`)* | `resolve_gender_by_voice` caught a `gender_by_voice`-flipped line whose voice print matched a known lead and reassigned it to that lead's voice. |
| `own_retain` *(in `cue_voices.f5.json`)* | Keeps the speaker's real badge (**банк** / **свой клон** / **ведущий**) | `resolve_gender_by_voice` detected a false gender flip and retained the speaker's real voice (`reason: gender_by_voice_own_retain`). |
| `donor_twin` | **донор** or **донор (реплика)** | Matched studio Russian **donor twin** from `models/espeech_donors` (Zero-TeraTTS fallback for cameos, <1 s speech, or single mismatched lines). |
| `manual` | **ручной** | Manually forced voice clip. |
| `host` | **ведущий** | Dedicated host voice (`host_voice` in TeraTTS/Vosk, or host's own clone in ESpeech). |
| `standin` | **замена** | Legacy stand-in pool voice (used when `f5.fallback: "teratts"`). |
| `neutral` / `teratts` / `generic` | **нейтральный** / **TeraTTS** / **общий** | Track's generic male/female fallback voice. |

> **Stale badge note:** If you already saved a `speaker` or `gender` fix for a line, the hint appends **`(в последней озвучке)`** to remind you that the displayed voice is from the *previous* render and may change once you click **«Переозвучить изменённое»**.

### What you can edit on a line

1. **«Русский текст» & manual stress (`+`):** Type `+` directly before the stressed vowel — e.g., `зам+ок`, `Ай+овы`. Manual stress overrides RUAccent and LLM checks, and the `+` is stripped before writing subtitles. Live syllable-rate feedback under the box tells you if the line fits (`быстро`, `на пределе`, `не влезет`, and how many syllables to trim).
2. **«Говорящий»:** Pick another speaker from the episode list. Selecting a speaker immediately loads their reference sample into **«Голос выбранного говорящего»** so you can compare voices by ear.
3. **«Пол голоса»:** Switch between **«Мужской»** and **«Женский»**.
4. **«Начало (с)» & «Конец (с)» (time overrides):** Shift or resize a line's start/end timestamps in seconds (millisecond precision, updates the live fit check). **Zero-re-synthesis reuse:** if you change *only* timing (not text, speaker, or gender), re-voicing repositions the existing WAV take without re-running TTS!
5. **«Не озвучивать эту реплику (останется оригинал)»:** Silences the dub on that line so the original audio plays through.
6. **Rescuing suppressed SDH non-speech lines (`text_corrected`):** Pure sound descriptions like `[laughter]` or `[DOOMSDAY ROARS]` are suppressed automatically (`non_speech`) and marked «не озвучивать». If a real spoken line was mistakenly treated as non-speech, simply **type the Russian text into «Русский текст»**, untick «Не озвучивать», and save — `stt.dub` treats any line with a manual `text` edit in `corrections.json` (`text_corrected`) as voiced speech and overrides `non_speech`.

### Instant «▶ Послушать правку» preview

Click **«▶ Послушать правку»** (choose engine under **«Движок для прослушивания правки»**: ESpeech, TeraTTS, or Vosk) to synthesize **just this one line** with your current form edits (text, `+` stress, speaker, gender, timing window) in a subprocess — without re-building the episode or saving yet.
- The rendered take is written to the shared `output/tts_cache`, so when you later click **«Сохранить правку»** and **«Переозвучить изменённое»**, that exact take is reused immediately!
- Click **«Сохранить правку»** to write to `corrections.json`, or **«Убрать правку»** to revert the line to the original translation.
- When finished editing all lines, pick engines (or leave empty to update all already-voiced engines) and click **«Переозвучить изменённое»**.

### Round-trip editing in Subtitle Edit

Expand **«Правка в Subtitle Edit (или другом редакторе субтитров)»** when fixing many lines at once:
1. Choose format (**ASS** is recommended for Subtitle Edit: speaker in *Actor*, gender in *Style* `Мужской`/`Женский`, skip via style `Не озвучивать`; **SRT** uses `[Speaker] text` without gender/skip) and scope (**«Вся серия»** or **«Только для проверки»**), then click **«Скачать реплики»**.
2. Edit in Subtitle Edit alongside the video.
   - **Do not edit the «Effect» column** (it stores the line ID `#N`) and do not add new lines.
   - **You can shift timings in ASS freely** (matched by `#N` regardless of shift distance; pure time shifts reuse existing WAV takes). In SRT, shifts must stay within 5 seconds.
   - Hidden `{...}` review hints in `--review` exports are ignored on import.
3. Upload the edited `.ass`/`.srt`, click **«Показать изменения»** to preview every diff and timing warning, click **«Записать правки»**, then click **«Переозвучить изменённое»**.

*(CLI equivalent: `subs_env/bin/python -m stt.subtitle_edit export|import <episode_dir> ...`.)*

---

## 5. Interactive Setup with `/dub-run`

If you use Claude Code, Codex, OpenCode, Antigravity, or Copilot in the repo directory, invoke **`/dub-run`** (or `/dub-run Season_49`, `/dub-run Season_49 S49E05`).

It runs `subs_env/bin/python -m ui.run_setup` under the hood and walks you through:
1. Checking current effective settings (showing whether each value comes from standard defaults, global config, `season_settings.json`, or a show profile).
2. Asking only the settings you want to review (Group A: content type, engines, LLM model, recognition, subtitles, text checks, transport; Group B: ESpeech steps, audio checks, parallelism, video size, vocal cache; Group C: M6/M7 improvements and mix tweaks), showing rough time and cost estimates for every choice.
3. Saving your choices globally, per-season (`season_settings.json`), or for that launch only, and launching the job in the background — where it immediately appears (and can be monitored or stopped) on the browser UI's **«Обработка»** tab.

---

## 6. Troubleshooting Matrix: Problem → Diagnosis → Fix

| Symptom / Problem | Likely Cause | How to Fix |
|---|---|---|
| **Run stops at start with `Missing environments or models`** | Worktree is missing shared symlinks (`lava_env`, `f5_env`, `xvoice_env`, `diarizen_env`, or `models/espeech_donors`). | Run `bash scripts/link_shared.sh` from repo root (links `~/subs_voiceover_shared`). `models/espeech_donors` is not in git: if your shared folder does not have it, either build your own pool from curated Russian studio clips with `subs_env/bin/python -m stt.donor_build --candidates-json <candidates.json> --out-dir models/espeech_donors`, or set `voiceover.engines.f5.fallback: "teratts"` and `crowd.f5_native: false` in `stt_config.local.json`. |
| **Run stops with exit code 75 (`SUBSCRIPTION_DOWN`)** | ChatGPT / OpenCode subscription timed out or hit rate limit, and `llm.fallback: false` blocked spending money. | Nonzero exits (including exit 75) enter `ошибка (код 75)`, where **«▶ Продолжить»** is **not** available (it only resumes `прервано`/`остановлено`). Wait and start again with **«Начать»** ($0 — completed stages and caches are reused automatically), OR explicitly pick **«API OpenRouter»** on **«Обработка»** (or `ui.run_setup launch --transport openrouter` / `/dub-run`; `--transport` is not a flag of `stt.run`) for a single paid run. |
| **Preflight error: `Unsupported settings for the source language`** | Non-English `show.source_lang` (e.g., `ja`) paired with English-only `cohere-transcribe` or `fuse`. | Pass `--show anime` (which sets `whisper-large-v3` and `fuse: []`), or switch `mode` to `fast`. |
| **Multi-audio MKV transcribed the wrong language (e.g., English dub instead of Japanese)** | No `--show` profile with matching `source_lang`, or MKV audio tracks have missing language tags. | Pass `--show anime` (sets `source_lang: "ja"`). Check the log warning listing streams; if tags are absent in the MKV, set the audio language tag with `mkvpropedit` or remux the target track as stream 0. |
| **A hero speaks in a generic/donor or bad/echoey voice in ESpeech** | No clean automatic reference clip was found, or the auto clip had music/noise. | Open **«Голоса сезона»** → click the person → **«Найти другой автоматически»** or **«✋ Указать отрывок вручную»** (pick a quiet interview range) → click **«Переозвучить ESpeech»**. |
| **One character's line was voiced by the wrong person or wrong gender** | Diarization/speaker error or false gender flip on that specific line. | Open **«Проверка и правка реплик»** → filter **«Для проверки»** → fix **«Говорящий»** or **«Пол голоса»** → test with **«▶ Послушать правку»** → **«Сохранить правку»** → **«Переозвучить изменённое»**. |
| **Many unnamed speakers got generic/donor voices** | Episodes were processed one-by-one without naming clusters first. | Run **«Подготовить весь сезон»** (`--prepare`) on all episodes → open **«Кто это?»** to name the groups → then run full dubbing. |
| **A word has the wrong Russian stress** | RUAccent and LLM voting mis-stressed a name or homograph. | In **«Проверка и правка реплик»**, add `+` before the stressed vowel (`зам+ок`, `Ай+овы`), check with **«▶ Послушать правку»**, save, and re-voice. |
| **A line sounds rushed or overlaps/pushes neighbors** | Russian translation has too many syllables for the time window (`> 6.7` syl/s). | Shorten the text in **«Проверка и правка реплик»** until the fit indicator under the box clears `не влезет` (or widen **«Начало»** / **«Конец»** slightly if there is silence). |
| **A real spoken line was skipped as `[non_speech]`** | Subtitle/SDH heuristics mistook the line for a sound description. | Open the line in **«Проверка и правка реплик»**, type the Russian text in **«Русский текст»**, uncheck **«Не озвучивать»**, save, and re-voice (`text_corrected` forces voicing). |
| **Dubbed voices are drowned out by loud background music** | `mix.voice_gain_db` / `mix.rest_duck_db` too gentle for that show. | Open **«Звук и размер видео»** → **«Найти самое громкое место»** → adjust sliders & **«Послушать»** → **«Сохранить настройки»** → **«Пересвести эту серию»** (minutes, no TTS re-run). |
| **CUDA out-of-memory error during run** | Parallel GPU tasks exceeded VRAM (especially on 8–12 GB cards). | In **«Настройки»**, set **«Параллельная работа на видеокарте»** to **«Никогда: всё по очереди»** (`gpu.parallel: "off"`), click **«Сохранить»**, and start a new launch with **«Начать»** on the same episodes and results folder (already-finished stages stay reused; **«▶ Продолжить»** keeps the frozen job config and would not apply the new GPU setting). |
| **Editing a few lines still takes several minutes to remix** | Full Demucs vocal separation cache was cleaned up to save disk space. | Enable **«Сохранять кэш вокала после сведения»** (`mix.keep_separation_cache: true`) in **«Настройки»** (~0.75 GB/h of video); future remixes take seconds. |
| **Global setting changes didn't affect my season** | That season has its own `<results>/season_settings.json` snapshot, or a show profile overrides that key. | Check the top of **«Настройки»** («Сейчас для сезона действуют…»). Click **«Убрать настройки сезона (вернуть общие)»** to inherit global settings again. |
| **Browser was closed or PC rebooted mid-run** | Normal — jobs run in a detached process group and record state in `output/ui_last_job.json`. | Re-open `http://127.0.0.1:7861` → **«Обработка»**: running jobs reconnect automatically; interrupted jobs show **«▶ Продолжить»**. |
