---
name: dub-run
description: Set up and start a Russian voice-over run (stt.run) for a season, one episode, a movie or a test piece. Invoke ONLY manually, when the user runs /dub-run or explicitly asks to configure or start a voice-over run. Shows the saved settings and the show profile, asks about the important ones with plain Russian explanations (video type, quality and money first, then time and disk, then new improvements), saves the answers for the project or the season, can open the UI, then launches the run as a background job.
disable-model-invocation: true
argument-hint: "[season | folder | video | SxxEyy | --show anime|movie ...]"
---

# /dub-run — set up and start a voice-over

The user runs this by hand to voice a season, an episode or a movie. Your job is to make the launch **easy and
informed**: start from the settings already saved, ask only what matters, explain every choice in plain Russian
(what changes in the dub, what it costs, how long it takes), save the answers where the user wants, and start
the run. The questions, option texts, per-content-type recommendations and reference numbers are in
[settings-guide.md](settings-guide.md) — read it before the first question.

Arguments: `$ARGUMENTS` (may be empty; harnesses without argument substitution pass them in the user's message).

This one canonical skill lives in `.agents/skills/dub-run/`; `.claude/skills/`, `.opencode/skill/` and
`.github/skills/` link to it. Works the same in Claude Code, OpenCode, Codex, Antigravity and GitHub Copilot.

## Ground rules

- **Where to run.** Every command is `subs_env/bin/python -m ui.run_setup <command>` run from the repository root
  (the `subs_voiceover_vosk_tts` checkout; it prints JSON). If the session is outside the repo, find the checkout
  (a folder with `ui/run_setup.py` and `subs_env/`) or ask the user for its path, then `cd` there.
- **Language.** Talk to the user in Russian, plainly; explain any term the first time. No JSON, keys or file dumps
  in the chat unless asked; name settings by their Russian labels.
- **Questions.** Use the harness's interactive question tool (`AskUserQuestion` in Claude Code, `question` in
  OpenCode, `ask_question` in Antigravity, or the equivalent): at most 4 questions per call, 2-4 options each,
  every option with a description, headers of at most 12 characters. The option matching the current value goes
  first and ends with ` · сейчас`. The user can always type their own answer. Without such a tool, ask the same as
  a short numbered list in one message and wait for the reply.
- **Settings layers.** The helper uses the same layers as the UI: `stt_config.json` (standard) → global file
  (`stt_config.local.json`) → the season's `season_settings.json` → the show profile (applied by `stt.run`, wins at
  run time). Never edit these files by hand; use `save`.
- **Secrets and roles.** Never print API keys or tokens (`env.keys` only says whether a key exists). Never act as a
  model in a pipeline step: you only choose settings and start the program.
- **Approved defaults.** The user approved the current Survivor pipeline by ear: do not push changes to its
  defaults. Offer, explain, let the user decide. Never offer to voice the on-screen captions, and never offer a
  "neutral voice when unsure".
- **Money.** Subscription first (ChatGPT via opencode, OpenCode Go). Never enable the paid OpenRouter fallback or
  `--transport openrouter` on your own: only after the user's explicit yes for this one launch, with the price.
- **One GPU job.** If `running.processes` is not empty, say what runs (offer `status`) and do not start another job
  unless the user explicitly says so after hearing that.

## Step 1. Which season, which show, what to do

1. Parse `$ARGUMENTS`: a season name (`Season_48`), a folder, a results folder `STT_*`, or a video file → TARGET;
   tokens like `S48E03` → episodes; `проба` / `test` → a test piece; `--show <name>` (or words «аниме», «фильм»,
   «movie») → the show profile.
2. No TARGET: run `seasons`. One season or a clear current one → use it and say which. Otherwise ask (header
   `Сезон`): up to 4 seasons, the current first; description = «готово X из Y, результаты в <results>».
3. Run `show <TARGET> [--show NAME]`. Tell the user briefly, only what is relevant:
   - `running` not empty → see «One GPU job»;
   - `env.f5_env` false → ESpeech cannot run; `env.xvoice_env` false → no Russian voice samples for ESpeech
     (English references are used); `env.espeech_donors` false → no ESpeech donor library (`donors_manifest.json`
     of `voiceover.engines.f5.donors_dir`): an ESpeech run with `fallback: "donor"` or `crowd.f5_native` stops at
     the start; fix with `bash scripts/link_shared.sh` or `subs_env/bin/python -m stt.donor_build`, or switch
     `voiceover.engines.f5.fallback` to `teratts` and `crowd.f5_native` off (Vosk / TeraTTS runs do not need it);
     `env.diarizen_env` false → speakers are found by pyannote (less accurate);
     `env.gpu` null or a CPU-only PyTorch → no usable video card, everything will be very slow;
   - `env.disk_free_gb` below ~5 GB per episode to voice → warn (rough figure); if the results drive is an NTFS
     disk mounted read-only (save or launch reports a read-only / permission error, or `mount` shows `ro`) → stop
     and say the disk must be remounted writable first;
   - `episodes[].duration_min` and `season.total_unfinished_min` give the minutes for the estimate (null → assume
     ~64 min per episode and say so).
4. **Show profile** (guide, «A0»). From `show`: `season.show` / `show_label` is the profile that will apply;
   `shows[]` lists all profiles (`name`, `label`, `auto_match`, `settings`).
   - A profile matched → «профиль шоу <label>: свои настройки, они главнее сохранённых» and list in one line what
     it turns on (guide, the cheat sheet).
   - None matched, but the path or file names look like anime (Japanese titles, fansub tags like `[SubsPlease]`,
     `[Erai-raws]`, OP/ED) or like a single feature film (one long video, a year in the name, no `SxxEyy`) → ask A0.
     `movie` never matches by itself (`auto_match: false`); `anime` matches only when the path contains «anime».
   - The user's choice becomes `--show NAME` for every later `show` and `launch` call (run `show` again with it).
5. Ask «Что озвучиваем» (guide, step «Что озвучиваем») unless the arguments already said it. For one episode ask
   which one. Remember the selection for `launch` (`--episodes`, `--all`, `--prepare`, test piece).

## Step 2. Start from the saved settings

Show one compact table of the settings the questions cover, from `show.settings` (`display` and `source`), grouped
like this:

```
Сезон Season_48 · профиль шоу: Survivor (базовый) · действуют настройки сезона
A. Качество, тип видео и деньги
  Движки ............. ESpeech, TeraTTS, Vosk      общие настройки
  Модель перевода .... Sol (через подписку, $0)    общие настройки
  ...
B. Время, диск и правки
  ESpeech ............ 32 шага                     стандарт
  Кэш вокала ......... не хранить                  стандарт
C. Новые улучшения M6 и тонкая настройка
  Акустическая чистка  вкл.                        стандарт
  Фильтр пения ....... выкл. (вкл. в профиле аниме)
  ...
Оценка: 4 серии × ~70 мин ≈ 4,5-5 ч; платно $0.
```

Mark values that come from the show profile. Then ask «С какими настройками запускать?» (guide, «Как настроить»):
«Как сохранено» → Step 5; «Важное» → group A; «Пройтись по всему» → A, B, C; «Готовый набор» → ask the preset,
then Step 5. If the cheat sheet recommends something for this content type that differs from the saved value,
say so in one line before this question.

## Step 3. The questions

Ask group by group in the guide's order, up to 4 questions per call; skip what does not apply:

- **A** — A1-A4 in one call, A5 (+A6 when it applies) in the next. A0 was asked in Step 1.
- **B** — B1-B4 in one call, B4b in the next (or with them when a question is skipped).
- **C** — C-M6 (the new improvements) in one call, then C1-C4, then C5 alone (it may lead to the UI).

After each group say in one line what changed and how it moves time, disk or money. Keep a list of changed keys
with new values; launch-only choices (`--show`, preset, transport, test piece) go to a separate list.

## Step 4. Where to save the changes

Only when a saved setting changed. Ask (header `Сохранить`) «Где сохранить изменения?»:

| Label | Effect |
|---|---|
| Для всего проекта | `save --scope global <TARGET> key=value ...` → the global file; every season without its own settings gets them. |
| Только для сезона <name> | `save --scope season <TARGET> key=value ...` → `<results>/season_settings.json`. If the season had no file yet, say plainly: the season gets its own copy of **all** settings and stops following later changes of the global ones (`forget-season` or the UI's «Убрать настройки сезона» undoes it). |
| Только для этого запуска | nothing is saved; the values go to `launch --set key=value`. |

Recommend «Только для сезона» when `season.has_own_settings`, and for anime or movie choices (they should not leak
into Survivor seasons); otherwise «Для всего проекта». One shell argument per pair, JSON values: `mode=fast`,
`voiceover.engines.f5.nfe=7`, `acoustic.audio_tagger=true`, `translate.tts_profile=auto`,
`'ui.engines=["f5","vosk"]'`. Report the `save` result in one line and any `warnings`. If `save` refuses a value,
use it for this run only via `--set` and say so. A key the show profile sets wins at run time — say so.

## Step 5. More improvements in the UI (offer once)

Ask (header `Интерфейс`) «Хотите улучшить что-то ещё? В интерфейсе есть то, чего нет в этих вопросах» with the
short list from the guide's last section. Options: «Нет, к запуску», «Открыть интерфейс», and, for a season not yet
prepared with ESpeech selected, «Сначала подготовить сезон» (prepare → «Кто это?» and «Голоса сезона» → voice).

«Открыть интерфейс»: run `ui --open`, give the `url`, say which tabs fit their goal and that the season is picked
at the top. Ask the user to come back and say «готово», then run `show` again and tell what changed. If the user
started the run from the UI, stop here and explain how to follow it (Step 7).

## Step 6. Confirm and launch

1. Run `launch <TARGET> <selection> --engines <A1, e.g. f5,teratts,vosk> [--show NAME] [--preset ...]
   [--transport openrouter] [--set k=v ...] [--preview-from M --preview-minutes N] [--prepare] --dry-run`
   (TARGET first; always pass `--engines`; the helper orders them itself).
2. Show a short card: season / movie and episodes, show profile, voice-overs, what differs from the standard
   (`changed_from_standard`, Russian labels), where results go (`out_root`), time estimate and the paid part
   (guide, «Reference numbers» and «Cost»), and one sentence: «речь, голоса, озвучка и проверка — на этом
   компьютере; перевод, имена и ударения — языковые модели (только текст)».
3. Ask (header `Запуск`): «Запустить», «Сначала пробный кусок 5 мин» (same settings, `--preview-from 10
   --preview-minutes 5` on the first selected episode), «Изменить настройки» (back to Step 2), «Отмена».
4. Run the same `launch` without `--dry-run`. On `busy` say what runs. On success: started, unit name, log path,
   it runs in the background and survives closing this chat, how to stop it (the `stop` command from the result),
   and that the UI tab «Обработка» shows progress with «Остановить» / «▶ Продолжить». If `detached` is `setsid`,
   warn that it may stop if the agent session restarts.

### If the run stops because the LLM does not answer (exit code 75)

«LLM STOPPED / LLM ОСТАНОВЛЕН» (in the log, `status` → `log_tail`, or the UI) means the subscription did not answer
or its limit is used up (or a step wanted a paid model this run may not pay for). Nothing was paid; finished stages
and received answers are kept. Explain this plainly and that continuing later with the same `launch` is free.
Relaunch with `--transport openrouter` (paid, this launch only, never saved) **only after the user's explicit
yes**, naming the price from the guide. After any run, if the log has «LLM paid in this run», tell the amount.

## Step 7. Following the run and fixing lines

- «Как идёт?» → `status <TARGET>`; one line per episode (stage, done or not) plus anything alarming from
  `log_tail`. Do not poll in a loop or sleep.
- A failed run continues with the same `launch` (finished stages are skipped) or the UI's «▶ Продолжить». Fix
  nothing in the code from this skill — report the error and suggest the user asks for a fix.
- After listening: line fixes go to «Проверка и правка реплик» (`corrections.json`); a new `launch` re-voices only
  the changed lines (guide, «Только в интерфейсе»).

## Helper commands (reference)

```
subs_env/bin/python -m ui.run_setup seasons
subs_env/bin/python -m ui.run_setup show [TARGET] [--show NAME]
subs_env/bin/python -m ui.run_setup save --scope global|season [TARGET] key=value ...
subs_env/bin/python -m ui.run_setup forget-season [TARGET]
subs_env/bin/python -m ui.run_setup launch [TARGET] [--show NAME] [--episodes S48E03 ...|--all]
    [--engines f5,teratts,vosk] [--preset main|upload|fast|previous] [--transport subscription|openrouter]
    [--set key=value ...] [--preview-from MIN --preview-minutes MIN] [--no-season-voices] [--prepare] [--dry-run]
subs_env/bin/python -m ui.run_setup status [TARGET]
subs_env/bin/python -m ui.run_setup ui [--port 7861] [--open]
```

TARGET: a season name, its source folder, its `STT_*` results folder or a video file; empty = the UI's current
season. Without `--episodes`/`--all`, `launch` takes every unfinished episode (or the video given as TARGET).
