# Settings guide for /dub-run

The questions of the skill, in the order they are asked, with the Russian texts to show. Every question
maps its answers to keys of `ui.settings.SETTINGS` (the "Настройки" tab of the UI), so they can be saved for the
project or the season with `ui.run_setup save`. Launch-only choices (`--show`, preset, transport, test piece) are passed to
`ui.run_setup launch` and are never saved.

How the groups differ (tell the user this when they ask «что из этого важно?»):

| Group | What it is | Ask when |
|---|---|---|
| **A. Обязательно спросить / важное** | Тип видео (профиль шоу), движки, модель перевода, распознавание, субтитры, проверки текста, оплата. Меняет то, как звучит дубляж и сколько он стоит. | «Важное» and «Пройтись по всему»; A0 whenever the video type is unclear. |
| **B. Влияет на время и диск** | Шаги ESpeech, проверки звука, параллельность, размер видео, кэш вокала. Звук почти не меняется. | «Пройтись по всему», or when the user is short on time or disk. |
| **C. Новые улучшения и тонкая настройка** | Новые улучшения M6 (акустика, фильтр пения, перегруппировка спикеров, длина перевода под движок, динамика громкости) и мелкие настройки (выкрики, дорожки, субтитры, громкость). | «Пройтись по всему», or when the cheat sheet recommends a change for this content type. |
| **Не трогать / только в интерфейсе** | Подписи на экране не озвучиваются, «нейтральный голос» не предлагать, функции профилей шоу (`voice_bank.identities`, `stitch`, пулы подменных голосов) не спрашивать; голоса героев, безымянные голоса, правка реплик, карточки стиля — в интерфейсе. | Never as questions; mention the UI once (step 5 of SKILL.md). |

Rules for every question:

- Take the current value from `show` → `settings[].effective` and put the option that matches it **first**, with
  ` · сейчас` at the end of its label. If another option is clearly better for the user's goal, say so in its
  description ("рекомендую, потому что ..."), do not reorder silently.
- Put the source of the current value into the question text when it is not the standard one:
  «(сейчас: 7 шагов — из настроек сезона)». Sources: `standard` → «стандарт», `global` → «общие настройки»,
  `season` → «настройки сезона», `show_override` present → «профиль шоу <label>» (the show profile wins over
  everything at run time; say so if the user tries to change such a key).
- Money: say "бесплатно" only when the model goes through the subscription (see "Cost" below). Time: give the
  numbers below as rough estimates ("примерно", "по замерам на S48E07").
- Never offer to voice the on-screen captions (`on_screen.voice` stays as it is) and never offer a "neutral voice
  when unsure" option: the user rejected both. Never offer the show-profile features (`voice_bank.identities`,
  `stitch`, stand-in pools) as a question: they belong to show profiles in `stt_config.json`.
- Skip a question that does not apply (ESpeech steps when ESpeech is not selected, transport when there is no
  subscription route, parallel options for a single short test piece).

## Reference numbers

Measured on a 64-minute Survivor episode (S48E07) on an RTX 4070 Ti SUPER 16 GB, all three voice-overs:
**65.7 min** in total (docs/history.md, "after speed-ups"). Main parts: recognition ~8 min, translation with
on-screen text ~4 min, stress ~2.5 min, ESpeech voice-over ~29 min (32 steps), TeraTTS ~10 min, Vosk on the CPU
at the same time. Scale by episode length (minutes of video / 64).

| Run | Per 64-min episode (rough) |
|---|---|
| ESpeech + TeraTTS + Vosk, ESpeech 32 steps | 65-75 min |
| the same, ESpeech 7 steps | ~50 min |
| TeraTTS + Vosk (no ESpeech) | ~35-40 min |
| Vosk only, preset «Быстрый» | ~30-40 min |
| episode already prepared (`--prepare` before) | 15 min less |
| several episodes in one run (`overlap_episodes`) | ~4 min less per episode |
| test piece of 5 minutes | ~10-15 min (models still load) |
| «Подготовить весь сезон» (`--prepare`) | 8-10 min per episode, no translation or voice-over |

### Cost

Only text goes to the language models; the sound never leaves the computer. Per 64-min episode, all stages on
luna through OpenRouter: about **$0.21** (two transcripts merged $0.025, glossary $0.004, names $0.003,
translation $0.036, stress check $0.14). Sol everywhere through OpenRouter: about **$1 per episode**. Cast lookup:
$0.01-0.03 per season. Stress votes of Gemini Argon through OpenRouter (only when the OpenCode Go plan is out of its
limit): ~$0.03-0.05 per episode.

What is free: a model whose name matches a pattern in `launch_defaults.llm.opencode` (e.g. `openai/*`) goes through
the ChatGPT subscription (opencode) and costs $0, as long as `env.opencode` is found and the run uses the
subscription transport; `opencode-go/*` models go through the OpenCode Go plan the same way. Everything else goes
through `llm.router` (OpenRouter, the only paid router) and is paid. With the user's usual settings (Sol through the ChatGPT subscription, the
stress vote of Gemini Argon through OpenCode Go and gpt-6-astra through ChatGPT) the run is free except the cast
lookup per season. When a subscription does not answer or its limit is used up, the run **stops** (exit code 75) instead
of paying; OpenRouter is used only after the user's explicit yes for that launch (then Argon's votes ~$0.03-0.05 per
episode, Sol ~$1 per episode). Compute this from `launch_defaults.llm` of the season instead of repeating these words
blindly.

## Шпаргалка: рекомендуемые настройки под тип видео

Show the matching row when the user is unsure, and when the saved values differ from the recommendation. «Сам
включает» = what the show profile turns on by itself (it wins over saved settings at run time); «Советую» = what to
offer; «Не включать» = what to warn against.

| Тип видео | Профиль | Сам включает | Советую | Не включать |
|---|---|---|---|---|
| **Survivor (базовый профиль)** | ничего не передавать | — (это одобренный на слух стандарт; люди без образца в ESpeech — голоса-доноры ESpeech, смешанные спикеры делятся по репликам, реплики другого пола получают подходящий голос) | Как сохранено: три движка, Sol через подписку, точное распознавание, субтитры с интернетом, все проверки текста. При нехватке времени — ESpeech 7 шагов. По желанию: перегруппировка спикеров (+чистота голосов на 10 из 10 серий), длина перевода под движок. | Не менять стандарт без просьбы; фильтр пения не нужен (почти нет песен). |
| **The Amazing Race (`amazing race`)** | находится сам по пути | Команды вместо племён, «личности» голосов и сшивка кусков голоса (в режиме ESpeech без образца используются нативные голоса-доноры; при `fallback: "teratts"` — подменные голоса TeraTTS). | Как Survivor; субтитры обязательно (по именам и меткам `>>` узнаются говорящие). | Не выключать профиль: без него своих голосов в 1,5 раза меньше. |
| **Аниме (`--show anime`)** | сам только если в пути есть «anime», иначе передать `--show anime` | Японская речь, сначала готовые субтитры, Whisper без второй расшифровки, без голосов сезона (`season_voices`), без слияния разных персонажей по голосу (банк голосов остаётся включён по имени персонажа), род реплики по голосу не меняется, фильтр пения (OP/ED), без задержки начала реплики. | Положить готовые субтитры в папку сезона или взять из видео: перевод идёт от них; сохранять «только для сезона». | **Перегруппировку спикеров НЕ включать** (на аниме она путает героев); не выключать фильтр пения. |
| **Фильм (`--show movie`)** | никогда сам — всегда `--show movie` | Сначала готовые субтитры, состав по одному фильму, без голосов сезона и банка голосов, сведение кусками по 15 мин (2-3-часовой фильм не съедает память). | Пробный кусок 5 мин перед полным запуском; кэш вокала, если после просмотра будете править реплики; сжатие видео для больших файлов. | Не ставить «Подготовить весь сезон» (серий нет); не включать банк голосов. |
| **Быстрая проба / тест** | как у видео | — | «Пробный кусок 5 минут» с теми же настройками, или набор «Быстрый» (только Vosk, без проверок) для проверки, что всё запускается. | Не судить о качестве по набору «Быстрый»: говорящие и ударения там заметно хуже. |

---

## Step «Что озвучиваем»

Header `Что делать`. Question: «Что сделать с сезоном <name>? Готово <finished> из <episodes> серий.»

| Label | Description | Launch |
|---|---|---|
| Все неготовые серии (N) | Озвучить все серии без готового видео одним запуском: так программа лучше узнаёт голоса героев по всему сезону и переводит следующую серию, пока озвучивается текущая. Примерно <time> и <cost>. | default selection |
| Одну серию | Выбрать одну серию (следующим вопросом). | `--episodes SxxEyy` |
| Пробный кусок 5 минут | Кусок одной серии, чтобы быстро послушать настройки (~10-15 мин). Результат в `<results>/_проба`, сезонные файлы не трогает. | `--preview-from 10 --preview-minutes 5 --episodes SxxEyy` |
| Подготовить весь сезон | Только распознание, надписи, кто говорит, голоса сезона; без перевода и озвучки. 8-10 мин на серию, потом каждая серия озвучивается на ~15 мин быстрее, а во вкладке «Кто это?» можно назвать безымянные голоса. | `--prepare --all` |

For «Одну серию» ask once more (header `Серия`) with up to 4 unfinished episodes as options (label = `label` of
the row, description = state and duration); the user types another code through "Other".

## Step «Как настроить»

Header `Настройки`. Show the settings table first (see SKILL.md), then ask «С какими настройками запускать?»

| Label | Description |
|---|---|
| Как сохранено | Ничего не менять: только подтвердить запуск. |
| Важное: качество и деньги | 2 коротких экрана: движки, модель перевода, распознавание, субтитры, проверки текста. |
| Пройтись по всему | Важное, потом что влияет на время, потом мелкие улучшения (4-5 экранов). |
| Готовый набор | Основной / Для облака / Быстрый / Прежний (следующим вопросом). Действует только на этот запуск. |

Presets (header `Набор`, labels from `show.presets[].label`): `main` best quality, three voice-overs; `upload` as
main plus video compressed to ~2 GB (+~5 min per episode, usually in parallel); `fast` Whisper only, season voices
off, no internet subtitles, Vosk only, no stress or speech checks (cheapest and fastest, clearly worse speakers and
stress); `previous` the old behaviour before 2.11 (for comparison only: no season voices or subtitles, old loudness, and
ESpeech as before the donor voices — TeraTTS for people without a clip, no split of mixed speakers, no voice by heard
gender, no shout layer). A preset is applied on top of the saved
settings for this run only (`launch --preset <name>`); after picking one, go straight to the launch step.

---

## A. Качество озвучки, тип видео и деньги

### A0 Show profile (launch only, `--show`) — header `Тип видео`

Ask only when no profile matched but the video looks like anime or a film, or the user mentions it (SKILL.md,
Step 1). Not saved: the profile is chosen per launch; `amazing race` and `anime` (with «anime» in the path) match by
themselves. «Какой это тип видео? От этого зависят настройки распознавания, говорящих и сведения.»

| Label | Launch | Description |
|---|---|---|
| Реалити-шоу (как Survivor) | — | Обычные настройки, одобренные на слух. |
| Аниме | `--show anime` | Японская речь, сначала готовые субтитры, фильтр пения в заставках, без голосов сезона. |
| Фильм | `--show movie` | Один длинный фильм: готовые субтитры, герои только этого фильма, сведение кусками по 15 мин (хватит памяти на 2-3 часа). |
| The Amazing Race | `--show "amazing race"` | Команды участников, свои голоса чаще. Обычно находится сам. |

Show only the options that make sense (2-4); put the profile that matched (or «как Survivor») first with ` · сейчас`.

### A1 `ui.engines` — header `Движки`, multiSelect

«Какие озвучки сделать? Каждая — отдельная звуковая дорожка в одном готовом видео.»

| Label | Description |
|---|---|
| ESpeech — голоса героев | Каждый участник говорит своим клонированным голосом. Самая живая озвучка и самая долгая: ~29 мин на 64-минутную серию при 32 шагах. Видеокарта, окружение f5_env. |
| TeraTTS | Мужской и женский голос плюс свой голос ведущего. ~10 мин на серию на видеокарте. |
| Vosk | Мужской и женский голос, работает на процессоре одновременно с остальными: общее время почти не растёт. |

Warn and drop ESpeech when `env.f5_env` is false. Value: list of `f5`, `teratts`, `vosk`.

### A2 `llm.model` — header `Перевод`

«Какая языковая модель переводит, сокращает длинные реплики и подбирает имена? От неё больше всего зависит, как
звучит русский текст.»

| Label | Value | Description (pick the cost words from "Cost") |
|---|---|---|
| Sol | `openai/gpt-6.1-sol` | Лучше перевод и имена. Через подписку — бесплатно; через OpenRouter — около $1 за серию. |
| luna | `openai/gpt-6-luna` | Дешевле (через OpenRouter около $0.2 за серию со всеми этапами), качество хорошее. |

### A3 `mode` — header `Распознание`

«Как распознавать английскую речь? Это основа: ошибки здесь переходят в перевод.»

| Label | Value | Description |
|---|---|---|
| Точный: Cohere + Whisper | `accurate` | Две расшифровки, языковая модель сводит их в одну: меньше пропущенных и перепутанных слов. ~$0.025 за серию на luna (через подписку бесплатно). |
| Быстрый: только Whisper | `fast` | На несколько минут быстрее и без затрат на сведение, но ошибок распознавания больше. |

### A4 `subtitles.enabled` + `subtitles.online` — header `Субтитры`

«Брать готовые английские субтитры? По именам и знакам смены говорящего в них программа узнаёт, кто говорит, а
значит — чьим голосом озвучить реплику.»

| Label | Keys | Description |
|---|---|---|
| Да, и искать в интернете | enabled true, online true | Своя папка сезона, дорожки в видео, база, архив, затем OpenSubtitles и Gestdown. Только текст, бесплатно. |
| Только свои и из базы | enabled true, online false | То же без запросов в интернет. |
| Не брать | enabled false | Кто говорит — только по голосу; обычно больше реплик уходит не тому герою. |

### A5 Text checks — header `Проверки`, multiSelect

«Какие проверки текста делать до озвучки? Они исправляют ударения и ошибки перевода.»

| Label | Key | Description |
|---|---|---|
| Голосование за ударения | `voiceover.stress_check` | Спорные ударения решают две модели голосованием (Gemini Argon через подписку OpenCode Go и GPT-6 Astra через подписку ChatGPT; исправление — только если согласны обе): ~28 исправлений на серию. Бесплатно. Если лимит подписки исчерпан, запуск останавливается и ничего не платит; через OpenRouter (около $0.03-0.05 за серию) — только с вашего разрешения. |
| Вычитка ударений (Sol) | `voiceover.stress_proofread` | Sol дважды перечитывает все реплики: ещё ~10 исправлений на серию, +3 мин. |
| Вычитка перевода (Sol) | `translate.proofread` | Sol ищет ошибки в русском переводе перед озвучкой. |
| Одно ударение имени на сезон | `voiceover.season_stress` | Имя героя звучит одинаково во всех сериях (файл `<сезон>.stress.json`). Бесплатно. |

Unticked = false. Mention the Sol cost through OpenRouter when Sol is not on the subscription.

### A6 Transport (launch only) — header `Оплата`

Ask only when `launch_defaults.llm.opencode` is not empty. «Как отправлять запросы к моделям OpenAI в этом
запуске?»

| Label | Launch | Description |
|---|---|---|
| Через подписку (opencode) | — | Бесплатно; если подписка не отвечает, запуск останавливается и ничего не платит (Sol может уступить Luna той же подписки). Платный OpenRouter — только по вашему явному разрешению. |
| Через OpenRouter API | `--transport openrouter` | Платно (см. цены выше), зато не зависит от лимитов подписки. Только для этого запуска, не сохраняется. |

---

## B. Влияет на время и диск (звук почти не меняется)

### B1 `voiceover.engines.f5.nfe` — header `ESpeech` (only when ESpeech is selected)

| Label | Value | Description |
|---|---|---|
| 32 шага | 32 | Лучшее качество: ~1,2 с на реплику, ~29 мин на 64-минутную серию. |
| 7 шагов | 7 | В 2 раза быстрее (~13 мин на серию, экономия ~15 мин); на слух почти так же, ошибок в словах столько же (0,77% против 0,83%). |

### B2 Local checks — header `Проверки звука`, multiSelect

«Какие проверки на компьютере делать? Бесплатно, но добавляют время.»

| Label | Key | Description |
|---|---|---|
| Проверять речь распознаванием | `voiceover.speech_check` | GigaAM слушает каждую реплику и переозвучивает, если пропали слова (~0,2 с на реплику, около 2 мин). Проверенные дубли кэшируются по хешу, так что при повторной озвучке после правок проверяются только новые. |
| Слушать ударения в дублях | `voiceover.listen_stress` | Переозвучивает реплики, где имя или омограф прозвучали с неверным ударением (1-7 на дорожку). ~0,3 с на реплику (около 3 мин на дорожку). |
| Читать надписи на экране | `ocr.enabled` | Имена из титров помогают узнать говорящего, надписи переводятся отдельной дорожкой субтитров. ~7 мин на 90-минутную серию на видеокарте, обычно параллельно с другим. Без неё пропадает перевод надписей. |

### B3 Parallel work — header `Параллельно`

«Как распределять работу? На результат не влияет, только на время.»

| Label | Keys | Description |
|---|---|---|
| Авто | `gpu.parallel` auto, `overlap_episodes` true, `voiceover.parallel_cpu` true | Следующая серия переводится, пока озвучивается текущая (−4 мин на серию), Vosk на процессоре рядом, тяжёлые задачи видеокарты рядом друг с другом, только если хватает памяти. |
| Всегда параллельно | `gpu.parallel` on, the two others true | Ещё быстрее; нужна видеокарта от 16 ГБ (`env.gpu`). |
| Всё по очереди | `gpu.parallel` off, `overlap_episodes` false, `voiceover.parallel_cpu` false | Медленнее, но надёжнее, если были сбои из-за памяти. |

### B4 `mix.video.compress` (+ `target_gb`) — header `Размер видео`

| Label | Keys | Description |
|---|---|---|
| Не сжимать | compress false | Видео как исходное (часто 4-6 ГБ). |
| Сжать до ~2 ГБ | compress true, target_gb 2 | Разрешение то же, меньше битрейт; +~5 мин на серию, обычно параллельно. Удобно для облака. |

The user may type another size through "Other" (target_gb).

### B4b `mix.keep_separation_cache` — header `Кэш вокала`

Ask together with B4 when there is a second call, or alone; recommend «Хранить» for a movie or when the user plans to
fix lines after listening. «Хранить ли разделённый звук (голоса отдельно от музыки) после сведения?»

| Label | Value | Description |
|---|---|---|
| Не хранить | false | Стандарт. Остаётся только компактный вокал (~30 МБ на час видео) для проверки реплик; после правки реплик сведение снова разделяет звук (несколько минут на серию). |
| Хранить | true | ~0,75 ГБ на час видео на диске, зато после правок в «Проверке и правке реплик» новое сведение занимает секунды. |

---

## C. Новые улучшения и тонкая настройка

### C-M6 New quality improvements — header `Улучшения`, multiSelect

«Новые улучшения речи и говорящих. Отмеченные включаются.» Unticked = false (for `translate.tts_profile`: null).
Put the show-profile value in the description when it overrides the choice (anime: «Фильтр пения» is always on).
At most 4 options per call: put `mix.match_dynamics` in the next call with C1-C3 if all five are needed.

| Label | Key | What changes in the dub · when ON · when OFF |
|---|---|---|
| Акустическая чистка | `acoustic.enabled` | Находит куски с «радио/телефонным» звуком, эхом, криком и плачем и не берёт их как образцы голоса для ESpeech и для определения пола: клоны чище, реже путается мужской/женский голос. Быстро, без интернета. **Стандарт — вкл.** Выключать только для сравнения. |
| Фильтр пения | `acoustic.audio_tagger` | Нейросеть (AST) находит чистое пение и музыку (заставки, песни) и не озвучивает их, а речь поверх музыки оставляет. ~5 с на серию. **Вкл.** для аниме (профиль включает сам), мюзиклов, шоу с песнями. **Выкл.** для Survivor: песен почти нет. |
| Перегруппировка спикеров | `speaker_refine.regroup_turns` | Заново собирает отрезки речи по голосам с запретом склеивать явно разных людей: реплики реже уходят не тому герою (лучше на 10 из 10 серий Survivor). **Можно вкл.** для реалити-шоу. **НЕ включать для аниме** — там она путает героев. |
| Длина перевода под движок | `translate.tts_profile` = `"auto"` | Перевод укорачивается по измеренной скорости речи выбранного движка (`calibration.json`), а не по общим 14 знакам в секунду: меньше ускоренной речи и обрезанных фраз. **Вкл.**, если серия уже озвучивалась этим движком (есть замер) или при повторной озвучке. Без замера работает как выключено. |
| Динамика громкости | `mix.match_dynamics` | Озвучка повторяет, где оригинал говорит тише или громче. На Survivor в слепом прослушивании разницы не было (8 из 8 сцен). **Вкл.** — для фильмов с шёпотом и криками, по желанию. **Стандарт — выкл.** |

### C1 `dub.interjections` + `crowd.enabled` — header `Выкрики`

| Label | Keys | Description |
|---|---|---|
| Как сейчас: обычные выкрики озвучиваются, поверх чужой речи — отдельный слой | overlap, crowd true | Рекомендуется (по умолчанию с 10.11). |
| Без слоя выкриков | overlap, crowd false | Выкрики поверх чужой речи остаются только в оригинале. |
| Не озвучивать выкрики в быстром обмене репликами | dense | Тише и спокойнее, но часть коротких реплик пропадёт. |
| Озвучивать все | keep | Даже поверх чужой речи в основной дорожке: бывает тесно. |

### C2 `mix.tracks` — header `Готовые видео`

| Label | Value | Description |
|---|---|---|
| Одно видео со всеми озвучками | combined | Одна mkv, озвучки — дорожки, переключаются в плеере. |
| Отдельное видео на каждый движок | separate | Несколько файлов: удобно, если плеер плохо переключает дорожки, но больше места. |

### C3 Extras — header `Дополнительно`, multiSelect

| Label | Key | Description |
|---|---|---|
| Русские субтитры всех реплик | `mix.subtitles` | Дорожка субтитров в видео (по умолчанию выключена в плеере). |
| Перевод надписей на экране | `on_screen.track` | Отдельная дорожка: русский текст закрывает английскую надпись. |
| Второй проход распознавания | `fill.enabled` | Whisper ещё раз слушает места, где речь есть, а слов нет (крики под музыку). +10-16 с на серию. |
| Список подозрительных реплик | `review` | Для вкладки «Проверка и правка реплик». |

### C4 Speakers, small — header `Говорящие`, multiSelect

| Label | Key | Description |
|---|---|---|
| Менять род реплики по голосу | `line_gender.override` | Когда обе модели уверены, что голос другого пола; такие реплики попадают в список для проверки. |
| Искать состав участников | `cast.enabled` | Википедия и поиск: одно написание имени на весь сезон. $0.01-0.03 на сезон. |
| Банк голосов сезона | `voice_bank.enabled` | Узнавать героев между сериями. |
| Хранить несжатый звук | `mix.keep_wav` | ~0,5 ГБ на серию; нужно только для ручного пересведения. |

### C5 Loudness — header `Громкость`

Show the current `mix.voice_gain_db`, `mix.rest_duck_db`, `mix.loudness_lufs`, then:

| Label | Description |
|---|---|
| Оставить как сейчас | Озвучка +3 дБ, музыка и шум под голосом −6 дБ, общая громкость −16 LUFS (стандарт). |
| Подобрать на слух в интерфейсе | Вкладка «Звук и размер видео»: самое громкое место серии, ползунки, «Послушать». Пересведение готовой серии — минуты, без переозвучки. |

Numbers typed through "Other" are saved as given (`mix.voice_gain_db`, `mix.rest_duck_db`, `mix.loudness_lufs`).

---

## Только в интерфейсе и само собой (for the «Ещё улучшения» step)

Things that need no question but are worth one sentence when relevant:

- **Карточки стиля героев** — файл `<сезон>.styles.json` рядом с глоссарием сезона или `character_styles.json` в
  папке серии: манера речи героя, «ты» или «вы» с кем, любимые словечки. Перевод учитывает их; после правки карточки
  серия переводится заново с учётом обновлённого стиля.
- **Быстрая переозвучка после правок** — правки в `corrections.json` (вкладка «Проверка и правка реплик») при новом
  запуске переозвучивают только изменённые реплики: проверка речи помнит уже проверенные дубли, переименование
  говорящего не зовёт языковую модель, смена пола запускает только исправление рода. С кэшем вокала (B4b) сведение —
  секунды.

| Tab | What it gives the dub |
|---|---|
| «Голоса сезона» | Послушать образец голоса каждого героя для ESpeech, найти другой автоматически или вырезать отрывок вручную; потом «Переозвучить ESpeech» — только реплики этих людей. Самое заметное улучшение дорожки ESpeech. |
| «Кто это?» | Назвать голоса, которые программа не узнала (лучше после «Подготовить весь сезон»): меньше реплик общим голосом. |
| «Настройки» | Голоса Vosk, TeraTTS и голос ведущего с кнопкой «▶ Послушать»; общий файл настроек. |
| «Звук и размер видео» | Громкость озвучки и музыки на слух, пробное сжатие 60 с. |
| «Проверка и правка реплик» | После озвучки: говорящий, пол, текст, ударение (`зам+ок`), «не озвучивать»; переозвучиваются только изменённые реплики. Также выгрузка в Subtitle Edit. |
| «Обработка» | Ход работы, контрольные точки, «Остановить» и «▶ Продолжить» (видит и запуск из этого скилла). |
