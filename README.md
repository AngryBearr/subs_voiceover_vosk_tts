# Russian Voice-Over for Video (TV Shows, Reality TV, Anime & Movies)

**English** | [Русский](docs/readme.md)

This repository turns an English or Japanese video (built and extensively tested on reality TV such as Survivor and The Amazing Race, with built-in profiles for Japanese anime and feature-length movies) into a finished `.mkv` with a Russian voice-over:

- up to three Russian audio tracks in one file (cloned per-character voices via **ESpeech**, plus **TeraTTS** and **Vosk**),
- the original audio track (copied untouched by default, or re-encoded at `mix.video.original_audio_kbps` when video compression is enabled; automatically picks the matching language stream in multi-audio MKVs via `show.source_lang`),
- Russian dialogue subtitles and a dedicated translated on-screen text track (captions, name cards, location titles).

Russian voices are mixed over the original soundtrack, which is cleanly ducked (separating original vocals from music with Hybrid Demucs so background music stays alive). Every speaking character gets their own cloned Russian voice — or, when a cameo/minor speaker has no usable clip, a matched studio Russian **donor twin** (Zero-TeraTTS default).

Everything runs on your own Linux machine via the **browser UI**, the **`/dub-run`** interactive assistant, or the **command line**.

## Documentation Map

| Guide | What you will find inside |
|---|---|
| **[Configuration Reference & Recipes](docs/configuration.md)** ([Русский](docs/configuration.ru.md)) | Why every config file exists (`stt_config.json`, `stt_config.local.json`, `season_settings.json`, `voiceover_config.json`, `ui.local.json`, `.env`), exact override layering, presets, show profiles, option-by-option reference with defaults, and ready-to-use recipes. |
| **[Browser UI, Editing & Troubleshooting Guide](docs/ui_guide.md)** ([Русский](docs/ui_guide.ru.md)) | Step-by-step walkthrough of every UI tab, manual voice clips, `voice_assignment` badges, time edits, instant `"▶ Послушать правку"` preview, Subtitle Edit round-trip, `/dub-run`, and a "Problem → Diagnosis → Fix" matrix. |
| **[Pipeline Architecture & Details](docs/stt_local.md)** | Deep technical dive into stages, models, LLM routing & costs, and benchmarks. |
| **[In-App Help (Russian)](ui/help.md)** | Concise Russian quick-reference displayed inside the UI «Справка» tab. |
| **[Roadmap](docs/roadmap.md)** · **[History](docs/history.md)** · **[Experiments](docs/experiments.md)** | Open tasks, completed milestones & measured results, and what was tried and discarded. |

## Contents

1. [What is local and what goes out to the network](#1-what-is-local-and-what-goes-out-to-the-network)
2. [Requirements](#2-requirements)
3. [Installation & Shared Folder](#3-installation--shared-folder)
4. [Keys and Personal Settings](#4-keys-and-personal-settings)
5. [Quick Start](#5-quick-start)
6. [Presets & Show Profiles](#6-presets--show-profiles)
7. [How the Pipeline Works, Stage by Stage](#7-how-the-pipeline-works-stage-by-stage)
8. [How Speakers Are Found](#8-how-speakers-are-found)
9. [Existing Subtitles](#9-existing-subtitles)
10. [Season Voices](#10-season-voices)
11. [Voice Engines & Zero-TeraTTS Donors](#11-voice-engines--zero-teratts-donors)
12. [Sound Level & Mixing](#12-sound-level--mixing)
13. [Video Compression](#13-video-compression)
14. [The Browser UI](#14-the-browser-ui)
15. [Output Files and Folders](#15-output-files-and-folders)
16. [Correcting Lines](#16-correcting-lines)
17. [Configuration](#17-configuration)
18. [Voicing Ready Russian Subtitles](#18-voicing-ready-russian-subtitles)
19. [Training the Speaker Model](#19-training-the-speaker-model)
20. [Tests](#20-tests)
21. [Repository Layout](#21-repository-layout)
22. [Further Reading](#22-further-reading)

---

## 1. What is local and what goes out to the network

| Step | Where it happens | What leaves your computer |
|---|---|---|
| Audio decoding, speech recognition, diarization, acoustic hygiene, singing filter, gender, OCR, voice synthesis, speech check, mixing, video encoding | your GPU / CPU | nothing |
| Fusing two transcripts, season glossary, speaker names, translation, proofreading, shortening long lines, stress check | a language model (text-only AI service) | text only: original lines, names, Russian lines |
| Cast of the season | Wikipedia article fetched by the program, or a web-searching LLM | show and season name from folder/file names |
| Existing subtitles (optional, on by default) | custom folder, embedded tracks, beside video, local base/archive, then online | show IMDb ID, season & episode number; subtitle file downloaded |
| Model downloads | Hugging Face, first run only | nothing from your files |

Audio and video **never** leave your machine. Online subtitle lookup can be disabled with `--preset fast` (local and embedded subtitles still work) or `subtitles.online: false`, while `--no-subtitles` disables all subtitle lookup.

Language models use OpenRouter by default, or your ChatGPT / OpenCode Go subscription at **$0** via OpenCode (with safe stop on exit code 75 instead of unplanned paid calls); see [Section 4](#4-keys-and-personal-settings) and [Configuration Reference §5.6](docs/configuration.md#56-language-models--subscription-routing).

---

## 2. Requirements

- **Linux.** The install/run scripts check for Linux and stop on other platforms.
- **NVIDIA GPU** with a driver supporting **CUDA 12.8 or newer**. `scripts/install.sh` warns below 12 GB VRAM. Measured on an RTX 4070 Ti SUPER (16 GB); on 8–12 GB cards set `gpu.parallel: "off"` (see [Configuration Reference §7](docs/configuration.md#7-practical-recipes)).
- **Disk space:** the installer warns below 40 GB free in the repo folder or Hugging Face cache (`~/.cache/huggingface` / `$HF_HOME`). Roughly: Python environments ~15 GB, downloaded models ~30 GB, working files ~2 GB per episode.
- **`git`, `curl`, and `uv`** (fast Python package manager; the installer offers to install it). No system `ffmpeg` is required.
- **Accounts and keys:**
  - free Hugging Face account + read token (`hf auth login`), and accepting gated terms for `pyannote/speaker-diarization-community-1` and `CohereLabs/cohere-transcribe-03-2026`;
  - OpenRouter API key (`OPENROUTER_API_KEY` in `.env`) and/or OpenCode subscription login (`opencode auth login`).
- **Licences:** several upstream models carry non-commercial licences (e.g., DiariZen weights CC BY-NC 4.0, X-Voice weights CC-BY-NC, age/gender classifier CC-BY-NC-SA-4.0, and donor voices). Review upstream model terms before any commercial use. The repository itself has no licence file yet.

---

## 3. Installation & Shared Folder

```bash
bash scripts/install.sh                      # creates subs_env, f5_env, diarizen_env, xvoice_env (not lava_env)
bash scripts/setup_envs.sh lava              # needed by default mix.widen.enabled: true (or set it false in stt_config.local.json)
bash scripts/install.sh --basic              # subs_env only (Vosk + TeraTTS + pyannote; needs compatible settings)
subs_env/bin/python -m stt.selftest          # verify GPU, packages, models, donor library, keys
subs_env/bin/python -m stt.selftest --quick  # same without downloading models
```

The installer checks prerequisites, creates the main Python environments (`main`, `f5`, `diarizen`, `xvoice`), downloads Vosk TTS, helps log in to Hugging Face, prompts for your OpenRouter key (saved into `.env`, never echoed), runs self-test (~30 GB first-time downloads), and can add a desktop menu entry. Re-run after `git pull` to pick up updates. Individual environments can be set up with `bash scripts/setup_envs.sh [main|f5|diarizen|xvoice|lava|qwen]`.

> **Fresh install notes:**
> - **Bandwidth widening (`lava_env`):** `scripts/install.sh` does **not** install `lava_env`, while the default config enables `mix.widen.enabled: true`. On a fresh install, also run `bash scripts/setup_envs.sh lava` — or set `{"mix": {"widen": {"enabled": false}}}` in `stt_config.local.json`.
> - **`--basic` installs:** Only `subs_env` is created. Because startup preflight stops if DiariZen, F5, X-Voice, or LavaSR remain configured without their environments, set `"diarizer": "pyannote-community-1"` in `stt_config.local.json` and either run with `--preset fast` or also set `"voiceover": {"engine": "teratts,vosk"}` and `"mix": {"widen": {"enabled": false}}`.

### Python environments

| Folder | What it is for |
|---|---|
| `subs_env` | Main environment: recognition, translation, Vosk & TeraTTS, acoustic hygiene, speech check, Demucs mixing, browser UI |
| `f5_env` | ESpeech (F5-TTS) cloned hero & donor voices (requires `subs_env` first) |
| `xvoice_env` | X-Voice cross-lingual Russian reference samples for ESpeech (CC-BY-NC weights, non-commercial only) |
| `diarizen_env` | DiariZen v2 default diarizer (without it, switch `diarizer` to `"pyannote-community-1"`) |
| `lava_env` | Bandwidth widening for narrowband/vintage cloned voices (`mix.widen.enabled`) |
| `stt_qwen_env` | Optional comparison environment for Qwen3-ASR; not used by the pipeline |

### Shared folder (`~/subs_voiceover_shared`)

Environments, `models/`, `output/`, `.env`, `stt_config.local.json`, and `ui.local.json` physically live **once** in `~/subs_voiceover_shared` (or `$SUBS_SHARED`) and are symlinked into every checkout/worktree via:

```bash
bash scripts/link_shared.sh
```

Never copy these into a worktree. `stt.run` runs a startup preflight (`stt/preflight.py`) and stops immediately with recovery instructions if any environment or model required by your config is missing.

### Models not stored in git

- **Fine-tuned speaker model (`models/speaker/resnet293-ft/avg_model.pt`, 115 MB):** hosted on [Hugging Face](https://huggingface.co/AngryBear9019/wespeaker-resnet293-survivor-ft). Downloaded once via the UI checkbox or `stt.run --download-voice-model` (without it, plain `resnet293` is used with a warning).
- **ESpeech donor library (`models/espeech_donors`):** 62 screened Russian studio voices (31 male, 31 female) used for Zero-TeraTTS fallbacks and native crowd shouts; **not committed to git** and checked by `stt.selftest` and preflight. Either link an existing shared folder (`~/subs_voiceover_shared` via `bash scripts/link_shared.sh`), build your own pool from curated Russian studio clips with `subs_env/bin/python -m stt.donor_build --candidates-json <candidates.json> --out-dir models/espeech_donors`, or on a fresh install without donors disable them in `stt_config.local.json` (`"voiceover": {"engines": {"f5": {"fallback": "teratts"}}}` and `"crowd": {"f5_native": false}`).

All commands below run from the repository root (`uv run -m ...` and `subs_env/bin/python -m ...` are equivalent).

---

## 4. Keys and Personal Settings

- **`.env`** (not in git): holds secret keys — `OPENROUTER_API_KEY` (default paid LLM router) and optional `DEEPSEEK_API_KEY` (see `.env.example`). Hugging Face tokens live in `hf auth login`, not `.env`.
- **`stt_config.local.json`** (not in git): personal overrides merged over `stt_config.json` (folders, preferred LLM, OpenCode subscription routing, UI global settings):

```json
{
  "paths": {"work": "/path/to/work", "finished": "/path/to/videos"},
  "llm": {"model": "openai/gpt-6.1-sol", "opencode": ["openai/*"], "router": "openrouter", "fallback": false},
  "ui": {"llm_transport_choice": true}
}
```

With `llm.opencode`, matching models go through your ChatGPT subscription via OpenCode (`opencode auth login`) at **$0**. If the subscription stalls, `sol` falls back free to `luna` (`llm.subscription_fallback`); if the subscription is completely unavailable and `fallback: false`, the run stops cleanly (exit code 75) without spending money. Paid OpenRouter runs are only made when you explicitly allow them. Never paste API keys into JSON files.

---

## 5. Quick Start

### Option A: Browser UI (recommended)

```bash
bash scripts/run_ui.sh        # opens http://127.0.0.1:7861 (PORT=... for another port)
```

Click **«＋ Новый сезон»** to connect a folder of episodes (results folder `STT_<season>` is suggested automatically), tick episodes on **«Обработка»**, choose a preset, and click **«Начать»**. You can close the browser — jobs run in the background and reconnect automatically. Full walkthrough: **[Browser UI Guide](docs/ui_guide.md)**.

### Option B: Interactive Assistant (`/dub-run`)

In Claude Code, Codex, OpenCode, Antigravity, or Copilot opened in this repository, invoke **`/dub-run`** (optionally `/dub-run Season_49` or `/dub-run Season_49 S49E05`). It shows your active season settings, explains time/cost trade-offs for key options, saves your choices (globally, per-season, or one-off), and launches the job in the background where the UI's **«Обработка»** tab tracks it live.

### Option C: Command Line

```bash
# Single episode end-to-end (ESpeech + TeraTTS + Vosk, checks, mix)
subs_env/bin/python -m stt.run /path/to/season/ep01.mkv

# Whole season by glob (quote the pattern so the shell does not expand it)
subs_env/bin/python -m stt.run "/path/to/season/*.mkv"

# Prepare a whole season up to speakers first (faster, cleaner season voices, unlocks "Кто это?")
subs_env/bin/python -m stt.run "/path/to/season/*.mkv" --prepare

# Japanese anime (auto-picks Japanese audio stream, subtitles-first, singing filter, OP/ED skip)
subs_env/bin/python -m stt.run "/path/to/anime/*.mkv" --show anime

# Feature-length movie (subtitles-first, 15-min chunked mixing)
subs_env/bin/python -m stt.run "/path/to/Movie.mkv" --show movie

# Inspect exact merged config and layer sources without running models
subs_env/bin/python -m stt.run --dump-config /path/to/season/ep01.mkv --preset main
```

Common flags (`subs_env/bin/python -m stt.run --help` lists all):

| Option | Meaning |
|---|---|
| `--preset NAME` | Overlay a named preset (`main`, `upload`, `fast`, `previous`) |
| `--show NAME` | Force a show profile (`amazing race`, `anime`, `movie`, or `none` to disable auto-match) |
| `--engine LIST` | Voice engines to render: `f5,teratts,vosk` (default: all three) |
| `--prepare` | Prepare all episodes up to `speakers` (no translation or TTS; ~8–10 min/ep) |
| `--until STAGE` | Stop after stage: `transcribe`, `glossary`, `speakers`, `translate`, `dub`, `stress`, `voiceover`, `check`, `mix` |
| `--force STAGE` | Recompute `STAGE` and everything after it |
| `--mode fast\|accurate` | Single-pass Whisper (`fast`) or Cohere + Whisper fused by LLM (`accurate`, default) |
| `--start SEC --duration SEC` | Process only a short excerpt for fast testing |
| `--no-subtitles` / `--no-season-voices` | Disable subtitle lookup or season-wide voice clustering |
| `--download-voice-model` | Download fine-tuned `resnet293-ft` speaker weights (115 MB, once) |
| `--out-root DIR` / `--config FILE` | Override working root or base config |

Completed stages and already-synthesized takes are cached — stopping (`Ctrl+C` or UI **«Остановить»**) and re-running resumes safely without repeating LLM calls or TTS takes.

*Measured timing:* a 64-minute Survivor episode (S48E07) on an RTX 4070 Ti SUPER (16 GB) with all three engines took **65.7 min** end to end (~50 min with ESpeech at 7 steps; ~35–40 min without ESpeech; ~15 min less if already `--prepare`d).

---

## 6. Presets & Show Profiles

### Presets (`--preset`)

| Preset | What it does |
|---|---|
| `main` *(default)* | Best quality: all three engines, season voices, subtitles + online, acoustic hygiene, Zero-TeraTTS donors, universal SDH suppression, stress & speech checks |
| `upload` | `main` + GPU video compression to ~2 GB/episode |
| `fast` | Whisper only, Vosk only, no season voices, no online subtitles, no stress/speech checks (for smoke tests only) |
| `previous` | Pre-M6/M7 legacy behavior (no season voices, subtitles, fill, crowd layer, donor twins, `split_mixed`, `resolve_gender_by_voice`, or SDH suppression; old loudness) |

### Show profiles (`--show`)

| Profile | Auto-match | What it adapts |
|---|---|---|
| **Survivor** *(base)* | Default | English reality TV standard (all M6/M7 defaults active) |
| **`amazing race`** | Path contains `amazing race` | Team name cards, voice-bank identities & stitched clips (~1.5x more own voices), no tribe blocklist |
| **`anime`** | Path contains `anime` (else `--show anime`) | Japanese audio (`source_lang: "ja"` → auto-picks `ja` stream in multi-audio MKVs), subtitles first, Whisper without English-only fusion, AST singing filter, OP/ED skip, separate characters per voice actor (`merge_identities: false`), `lead_ms: 0` |
| **`movie`** | Manual only (`--show movie`) | Subtitles first, generic cast, no season voices/voice bank, 15-minute chunked mixing for 2–3 h films |

Full details and custom profile options: **[Configuration Reference §3–§4](docs/configuration.md#3-built-in-presets-presets)**.

---

## 7. How the Pipeline Works, Stage by Stage

Stages (`--until` / `--force`): `transcribe`, `glossary`, `speakers`, `translate`, `dub`, `stress`, `voiceover`, `check`, `mix`.

1. **`transcribe` (local).** Selects the audio stream matching `show.source_lang` in multi-audio MKVs, runs ASR (`accurate`: Cohere + Whisper fused by LLM + forced alignment; `fast` / non-English: Whisper; or verified existing subtitles first when `show.subtitles_first: true`), scans video for burned-in captions/name cards (OCR), profiles every segment for **acoustic hygiene** (radio/echo/scream tags, plus optional AST **singing filter**), runs the second-pass `fill` recovery on missed speech under music/noise, looks up existing subtitles, and diarizes speakers.
2. **`glossary`.** Builds a season glossary of names, places, and terms with consistent Russian spellings, plus a one-time season cast list from Wikipedia/web search (`cast.enabled`).
3. **`speakers`.** Names speakers and assigns gender using the glossary, cast, OCR name cards, season voice bank, and subtitle hints, then runs `season_voices` across all prepared episodes.
4. **`translate`.** Translates lines under timing constraints (fixed CPS or adaptive `translate.tts_profile: "auto"`), respects optional character style cards (`<season>.styles.json`), shortens overlong lines, fixes first-person grammatical gender, and proofreads (`translate.proofread`).
5. **`dub`.** Builds each engine's dubbing script (`dub.ru.<engine>.json`): suppresses pure SDH non-speech lines (`[laughter]`, `[DOOMSDAY ROARS]`, `♪ ... ♪` via universal `preserve_non_speech: true`, stripping inline cues like `[WHISPERING]`), skips OP/ED if enabled, leaves burned-in on-screen captions as translated text over original sound (`on_screen.voice: "text"`), routes overlapping interjections to the ambient `crowd` layer, applies `corrections.json`, and assigns per-line voices (recording `voice_assignment` metadata).
6. **`stress`.** Places Russian stress marks with RUAccent + dictionary fallback, resolves disputed words and names via 3-LLM voting (`stress_check`), runs full-episode proofreading (`stress_proofread`), and locks one stress per name across the whole season (`season_stress`). Manual `+` marks (`зам+ок`) always win.
7. **`voiceover` (local).** Synthesizes each line with the selected engines (reusing unchanged takes from `output/tts_cache` and reusing existing WAVs on pure time shifts) and fits them cleanly onto the timeline without collisions.
8. **`check` (local).** Verifies every take's pronunciation with GigaAM-v3 (`speech_check`, re-synthesizing garbled takes) and checks stresses in audio (`listen_stress`). Writes `review.json` / `review.srt` highlighting suspicious lines for human review.
9. **`mix` (local).** Separates original vocals from music with Hybrid Demucs, widens narrowband cloned voices (`lava_env`), adds the `crowd` shout layer, mixes to `-16 LUFS` (in 15-min chunks for movies), optionally compresses video on GPU, and muxes all Russian audio tracks, the original audio, on-screen text ASS track, and full Russian subtitles into `<name>.ru.mkv`.

---

## 8. How Speakers Are Found

Chain (designed for noisy multi-speaker reality TV):

1. **DiariZen v2** diarization with exclusive overlap layer (or pyannote without `diarizen_env`).
2. **ResNet293 turn refinement** (`speaker_refine`, plus optional M6 `regroup_turns` cannot-link regrouping for reality TV — never enable on anime).
3. **Word-level Viterbi pass** (`word_speakers`, `stt/boundaries.py`) using 1-second word voice prints.
4. **Existing subtitle hints** (SDH speaker labels + `>>` turn marks).
5. **Season voices** (`stt/season_voices.py`, `resnet293-ft`) across all prepared episodes.
6. **LLM naming** + voice bank + cast + OCR name cards + per-line acoustic-aware gender checks (`line_gender`).

*Honest benchmarks:* before season voices, ~63.5% of SDH-labeled S51 lines landed on their person; S20 turn-change F1 rose from 0.841 to 0.878. With season voices, see [Section 10](#10-season-voices). Plan to skim flagged lines in **«Проверка и правка реплик»**.

---

## 9. Existing Subtitles

`stt.subtitles` looks for original-language subtitles in this priority order:
1. Custom season folder (`subtitles.folder`, `.srt` files with `SxxEyy`);
2. Embedded text subtitle tracks inside the video (SDH first);
3. `.srt` / `.vtt` files beside the video or in `subs/`;
4. Local subtitle base (`subtitles.base`) and archive (`subtitles.archive`);
5. Keyless online lookup (`subtitles.online`: OpenSubtitles Stremio addon, then Gestdown) via `subtitles.imdb`.

Candidates are ranked by quality (**speaker labels > `>>` turn marks > plain text**), stopping further search as soon as speaker labels are found. Named lines pin words to their speaker; `>>` marks lower the Viterbi switch penalty; in `subtitles_first` profiles (`anime`, `movie`), verified subtitles drive transcript text and timing directly while ASR still runs to validate alignment and assign speakers. Results are cached in `subs.source.json`. Disable with `--no-subtitles`.

---

## 10. Season Voices

`stt.season_voices` (on by default, model `resnet293-ft`) builds a voice print per named person across all prepared episodes (≥20 words) and re-assigns every word across the season's cast plus unnamed residuals, keeping one-off guests confined to their home episodes (`guests: "home"`). Already-translated episodes (`subs.ru.json`) are never overwritten unless `--force speakers` is passed.

| Measured benchmark (`docs/experiments.md`) | Before | With season voices |
|---|---|---|
| S51 SDH-labeled lines on their person (E01–E05) | 68.4% | 71.6% |
| S20 turn-change F1 (4 episodes) | 0.879 | 0.897 |
| S29 turn-change F1 (E01, E03, E07) | 0.860 | 0.871 |
| S51 named words: right / wrong / unnamed | 63.7 / 29.5 / 6.8% | 69.4 / 30.6 / 0% |

---

## 11. Voice Engines & Zero-TeraTTS Donors

Default: `voiceover.engine: "f5,teratts,vosk"` (Vosk runs on CPU in parallel with GPU engines via `voiceover.parallel_cpu`).

| Engine (`--engine`) | Runs on | How voices work |
|---|---|---|
| **`f5` ESpeech** | GPU (`f5_env`) | Clones each named character from a 5–9 s reference clip in the season voice bank, converted into a clean **Russian reference sample** via X-Voice (`xvoice_env`, CC-BY-NC). Speakers without a bank clip get a per-episode own-voice sample from ≥1 s of clean speech (retrying on Demucs vocals via `demucs_recovery`). Mixed clusters are split per line (`own_voice.split_mixed`). Lines whose gender flipped by voice are resolved against known leads (`resolve_gender_by_voice`). Everyone still left (cameos, <1 s speech, and `crowd.f5_native` shouts) gets a matched **studio Russian donor twin** from 62 voices in `models/espeech_donors` (`fallback: "donor"` → **0% TeraTTS**). |
| **`teratts` TeraTTS** | GPU (`subs_env`) | Female blend (`ru_f1+ru_f2`), male (`ru_m5`), and dedicated host voice (`host_voice: "eng_m3+eng_m4"`). |
| **`vosk` Vosk** | CPU (`subs_env`) | Built-in multi-speaker Russian model (default speaker IDs `49` female and `56` male out of 57 voices), plus TeraTTS host voice. |

GPU concurrency is governed by `gpu.parallel` (`"auto"` checks VRAM via `nvidia-smi` with a 1.5 GB margin; `"on"` always overlaps; `"off"` runs strictly sequentially).

---

## 12. Sound Level & Mixing

Defaults: dub `+3 dB`, separated music/effects `-6 dB`, original voices `-12 dB` (Hybrid Demucs `duck: "voices"`), normalized to `-16 LUFS` with peak limiting. Narrowband cloned voices from older seasons are widened via `lava_env` (`mix.widen.enabled: true`). Set `mix.keep_separation_cache: true` (~0.75 GB/h) if you plan to edit lines and remix in seconds.

Audition levels on a 45 s excerpt in UI **«Звук и размер видео»** or via `stt.mix_preview`, then apply without re-voicing using `--force mix`.

---

## 13. Video Compression

Off by default (`mix.video.compress: false`; turned on by `--preset upload`). Re-encodes video at original resolution using `hevc_nvenc` (or `h264_nvenc`, CPU fallback `libx265`/`libx264`) to hit `target_gb` (default `2.0` GB, preserving all audio & subtitle tracks).

```bash
subs_env/bin/python -m stt.video_compress FILE --sample-minute 10 --sample-seconds 60  # 60s quality preview
subs_env/bin/python -m stt.video_compress FILE --target-gb 2 --codec hevc_nvenc        # -> <stem>.small.mkv
```

---

## 14. The Browser UI

Launch with `bash scripts/run_ui.sh` (`http://127.0.0.1:7861`). Seven tabs under a shared **Season Bar** and persistent **Status Strip**:

- **«Обработка»** — episode status & subtitle provenance table, presets, quick toggles, trial excerpt (`_проба`), **«Подготовить весь сезон»**, live checkpoints, and crash-safe **«▶ Продолжить»**.
- **«Голоса сезона»** — listen to every hero's ESpeech clip, find another automatically, cut a manual clip from time ranges (`12:30-12:41`), recount season voices, check cross-episode name conflicts, and re-voice only changed heroes.
- **«Кто это?»** — listen to short snippets of unnamed speaker clusters and assign names before translation.
- **«Проверка и правка реплик»** — review flagged lines, inspect `voice_assignment` badges (`банк`, `свой клон`, `подкластер`, `герой: …`, `донор`), edit text / `+` stress / speaker / gender / `start`-`end` timing, audition immediately with **«▶ Послушать правку»**, rescue suppressed SDH lines, round-trip with Subtitle Edit, and re-voice only changed lines.
- **«Звук и размер видео»** — A/B audition loudness sliders on the loudest 45 s spot, remix without re-voicing, and compress finished videos.
- **«Настройки»** — global (`stt_config.local.json`) vs. per-season (`season_settings.json`) settings, voice auditioning (**«▶ Послушать»**), and TTS cache cleanup.
- **«Справка»** — in-app Russian help (`ui/help.md`).

Complete walkthrough & troubleshooting table: **[Browser UI Guide](docs/ui_guide.md)**.

---

## 15. Output Files and Folders

Controlled by `paths` (`work`, `season`, `finished`, `finished_folder: "STT_{season}"`). Inside `<episode>/`: `subs.en.json`, `subs.ru.json` (+ `.srt`), `dub.ru.<engine>.json`, `dub.report.<engine>.json`, `stress.json`, `speakers.json`, `acoustic.json`, `glossary.json`, `ocr.json`, `words.json`, `fill.json`, `subs.source.json`, `subtitle_hints.json`, `season_voices.json`, `gender_resolve.json`, `corrections.json`, `voiceover.<engine>/` (`export/track.wav`, `report.md`, `speech_check.md`), `review.json`, `review.srt`, `logs/`.

Finished video: `<name>.ru.mkv` (all engines as switchable tracks ordered by `mix.track_order`, plus original audio, on-screen text track, and Russian subtitles), or `<name>.ru.<engine>.mkv` with `mix.tracks: "separate"`.

---

## 16. Correcting Lines

Fix wrong speaker, gender, text, stress (`+` before the stressed vowel, e.g. `зам+ок`), skip flags, or timing (`start`/`end` in ms) in `<episode>/corrections.json` via:
- UI tab **«Проверка и правка реплик»** (with instant **«▶ Послушать правку»** preview), or
- **Subtitle Edit** round-trip: `subs_env/bin/python -m stt.subtitle_edit export <episode> [--review] [--srt]` and `... import <episode> <file> [--dry-run]`. Keep the ASS *Effect* column (`#N`) intact; timings in ASS can be shifted freely, and **pure time shifts reuse existing WAV takes with zero re-synthesis**.

```json
{"123": {"gender": "female"}, "130": {"speaker": "Julie McGee"}, "140": {"text": "Новый текст"}, "141": {"skip": true}, "142": {"start": 12450, "end": 14900}}
```

Re-running `stt.run` (or clicking **«Переозвучить изменённое»**) synthesizes only modified lines and rebuilds the episode in minutes.

---

## 17. Configuration

Every file, layer order, preset, show profile, option default, and practical recipe is documented in **[docs/configuration.md](docs/configuration.md)** ([Russian](docs/configuration.ru.md)).

Quick layering summary:
- **CLI:** `stt_config.json` → `stt_config.local.json` → `--preset` → show profile (`--show` / auto) → CLI flags. Verify with `subs_env/bin/python -m stt.run --dump-config [video]`.
- **UI & `/dub-run`:** `stt_config.json` → global settings file → `<results>/season_settings.json` → preset → «Обработка» form → show profile (applied at runtime).

---

## 18. Voicing Ready Russian Subtitles

```bash
uv run -m voiceover.pipeline run <subs.json> --out <dir>
```

Voices pre-translated Russian subtitle JSON using `voiceover_config.json` (presets in `stt_config.json` do not apply). The legacy classic CLI (`pipeline.py`, `utils.audio_mixer`) is archived at git tag `legacy/gen1-gen2`.

---

## 19. Training the Speaker Model

`models/speaker/resnet293-ft/avg_model.pt` is WeSpeaker ResNet293 fine-tuned on 1-second Survivor speech windows from 334 speakers across 20 seasons (lowering S51 E01–E05 same/different-voice error from 25.0% to 20.6%). Reproducible research scripts live in `scripts/speaker_training/` (`build_words.py` → `align_lines.py` → `build_dataset.py` → `train.py`; data in `output/subs_train`).

---

## 20. Tests

```bash
subs_env/bin/python -m pytest tests -q
```

---

## 21. Repository Layout

| Path | What is there |
|---|---|
| `stt/` | Main pipeline: `run.py` (CLI entry), `config.py`, `shows.py`, `preflight.py`, `audio.py`, ASR, diarization, `acoustic.py`, `season_voices.py`, `voice_bank.py`, `own_voice.py`, `donor_cast.py`, `gender_resolve.py`, `translate.py`, `dub.py`, `crowd.py`, `mix.py`, `video_compress.py`, `subtitle_edit.py` |
| `voiceover/` | TTS engines (Vosk, TeraTTS, ESpeech/F5, X-Voice), timeline solver, stress & speech checks, TTS cache |
| `ui/` | Gradio browser UI (`dub_app.py`, tabs in `ui/tabs/`, `voices.py`, `who.py`, `line_preview.py`, `run_setup.py`, `help.md`) |
| `utils/` | Shared helpers: text normalization (`text_normalizer.py`), LLM core & routing (`llm_core.py`, `llm_route.py`), `atomic_io.py`, `ffmpeg` wrappers |
| `synthesize/` | Vosk TTS CLI and ONNXRuntime provider/thread wrappers |
| `scripts/` | `install.sh`, `setup_envs.sh`, `link_shared.sh`, `run_ui.sh`, `status.py`, `speaker_training/` |
| `.agents/skills/dub-run/` | Interactive `/dub-run` launch skill (symlinked for Claude Code, OpenCode, Codex, Antigravity, Copilot) |
| `tests/` | Unit tests |
| `docs/` | User & technical documentation (`configuration*.md`, `ui_guide*.md`, `stt_local.md`, `roadmap.md`, `history.md`, `experiments.md`) |
| `stt_config.json`, `voiceover_config.json` | Shared defaults |
| `models/`, `output/` | Models & results (not in git; symlinked from `~/subs_voiceover_shared`) |

---

## 22. Further Reading

- **[docs/configuration.md](docs/configuration.md)** ([Русский](docs/configuration.ru.md)) — complete configuration reference and practical recipes.
- **[docs/ui_guide.md](docs/ui_guide.md)** ([Русский](docs/ui_guide.ru.md)) — browser UI walkthrough, line editing, badges, and troubleshooting matrix.
- **[docs/stt_local.md](docs/stt_local.md)** — detailed pipeline internals, models, LLM costs, and benchmarks.
- **[ui/help.md](ui/help.md)** — concise Russian help shown inside the app.
- **[docs/roadmap.md](docs/roadmap.md)** · **[docs/history.md](docs/history.md)** · **[docs/experiments.md](docs/experiments.md)** — roadmap, milestone log, and experiments.
- **[AGENTS.md](AGENTS.md)** — repository rules and engineering conventions.
