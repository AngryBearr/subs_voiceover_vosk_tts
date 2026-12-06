"""Settings page of the UI: the options of ``stt_config.json`` people change, kept in the global settings file
(``stt_config.local.json`` unless another file is chosen, see ``ui.season_settings``).

Only values that differ from ``stt_config.json`` are written, so the rest follows future defaults;
other personal keys of the file (LLM through a subscription, folders) are never touched.
The folders (``paths``) are not settings of the page any more: the season picked on top of the page sets them
for every job (``ui.seasons``); the keys stay in the config for the command line.
"Reset" removes the page's own keys from the file.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.atomic_io import write_text_atomic

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = REPO_ROOT / "stt_config.json"
LOCAL = REPO_ROOT / "stt_config.local.json"
TERATTS_VOICES = ["ru_f1+ru_f2", "ru_f1", "ru_f2", "ru_m5", "ru_m1"]  # offered first; any style of the model works
VOSK_SPEAKERS = 57  # vosk-model-tts-ru-0.10-multi
VOSK_CONFIG = REPO_ROOT / "models" / "vosk-model-tts-ru-0.10-multi" / "config.json"
VOSK_FEMALE = {1, 2, 4, 5, 6, 11, 15, 16, 18, 19, 22, 24, 29, 33, 36, 38, 42, 44, 46, 48, 49, 51, 53}  # by first name
VOSK_NO_GENDER = {9, 35, 40}  # chiffa, nebesky_jam, prometey: not a person's name


@dataclass(frozen=True)
class Setting:
    path: tuple[str, ...]
    label: str
    kind: str  # bool | choice | number | integer | text | folder | voice | vosk_voice | engines
    group: str
    choices: dict[str, Any] = field(default_factory=dict)  # label -> value (choice, engines)
    info: str = ""
    nullable: bool = False  # an empty text means null


ENGINES = {"Vosk": "vosk", "TeraTTS": "teratts", "ESpeech (голоса героев)": "f5"}
MODES = {"Точный: Cohere + Whisper + LLM": "accurate", "Быстрый: только Whisper": "fast"}
VIDEO_CODECS = {"H.265 (меньше размер, новые плееры)": "hevc_nvenc",
                "H.264 (играет везде, качество ниже при том же размере)": "h264_nvenc"}
GPU_PARALLEL = {"Авто: только если видеопамяти хватает с запасом": "auto",
                "Всегда параллельно (нужна карта от 16 ГБ)": "on",
                "Никогда: всё по очереди": "off"}
MODELS = {"luna: дешевле, качество хорошее": "openai/gpt-6-luna", "Sol: лучше перевод, дороже": "openai/gpt-6.1-sol"}


class SettingsError(ValueError):
    """Values the page cannot save; ``problems`` are messages for the page."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems

SETTINGS: list[Setting] = [
    Setting(("ui", "engines"), "Движки, отмеченные при запуске", "engines", "Запуск", ENGINES),
    Setting(("voiceover", "parallel_cpu"), "Vosk одновременно с TeraTTS и ESpeech (Vosk на процессоре)", "bool",
            "Запуск"),
    Setting(("gpu", "parallel"), "Параллельная работа на видеокарте", "choice", "Запуск", GPU_PARALLEL,
            info="Авто: надписи на экране, сведение звука и сжатие видео идут рядом с другими задачами только если "
                 "видеопамяти хватает с запасом (сначала смотрим, сколько её на карте и сколько свободно); иначе "
                 "задачи идут по очереди (медленнее, но без сбоев)"),
    Setting(("overlap_episodes",), "Переводить следующую серию, пока озвучивается текущая", "bool", "Запуск",
            info="Работает, когда в одном запуске несколько серий. Перевод следующей серии идёт через языковую "
                 "модель и видеокарту не занимает; экономит около 4 минут на серию"),
    Setting(("subtitles", "enabled"), "Брать готовые английские субтитры", "bool", "Субтитры",
            info="По ним программа узнаёт, кто говорит: имена в субтитрах и знаки смены говорящего"),
    Setting(("subtitles", "online"), "Искать субтитры в интернете", "bool", "Субтитры"),
    Setting(("subtitles", "base"), "База субтитров", "folder", "Субтитры", nullable=True,
            info="Папка, собранная командой stt.subtitle_base: лучший файл для каждой серии"),
    Setting(("subtitles", "folder"), "Своя папка субтитров сезона", "folder", "Субтитры", nullable=True,
            info="Файлы .srt с кодом серии SxxEyy; задавайте в настройках сезона, она проверяется первой"),
    Setting(("mode",), "Распознавание", "choice", "Распознавание", MODES),
    Setting(("diarizer",), "Кто когда говорит", "choice", "Распознавание",
            {"DiariZen v2 (точнее; окружение diarizen_env)": "diarizen-v2",
             "pyannote community-1": "pyannote-community-1"}),
    Setting(("speaker_refine", "model"), "Уточнять спикеров по голосу", "choice", "Распознавание",
            {"Да (ResNet293)": "resnet293", "Нет": "none"}),
    Setting(("speaker_refine", "regroup_turns"), "Перегруппировать короткие реплики по голосу (реалити-шоу)",
            "bool", "Распознавание",
            info="Повышает чистоту голосов в реалити-шоу Survivor и The Amazing Race; для аниме выключать"),
    Setting(("acoustic", "enabled"), "Акустическая гигиена (фильтр радио, эха и криков при выборе голоса)",
            "bool", "Распознавание",
            info="Помечает узкополосный звук ТВ/радио, эхо и крики, чтобы не брать шумные образцы голоса "
                 "и не менять пол говорящего по ошибке"),
    Setting(("acoustic", "audio_tagger"), "Нейросетевой фильтр пения и музыки (AST)", "bool", "Распознавание",
            info="Проверяет подозрительные отрезки (+~5 с/серия), убирает чистое пение и заставки OP/ED, "
                 "сохраняет речь поверх музыки; для аниме включается автоматически"),
    Setting(("line_gender", "enabled"), "Пол неопознанных спикеров по голосу каждой реплики", "bool", "Распознавание"),
    Setting(("line_gender", "override"), "Менять род реплики по голосу (если обе модели уверены)", "bool",
            "Распознавание", info="Меняется только род, не герой; такие реплики попадают в список для проверки"),
    Setting(("ocr", "enabled"), "Читать надписи на экране (имена в титрах)", "bool", "Распознавание"),
    Setting(("on_screen", "voice"), "Чем озвучивать строки, подписанные на экране", "choice", "Озвучка",
            {"Только русский текст на экране (рекомендуется)": "text", "Озвучивать нейтральным голосом": "neutral",
             "Озвучивать голосом героя": "hero"},
            info="Строки, которые шоу само подписывает на экране (крики на испытаниях, шёпот, речь под шум), "
                 "распознаются по картинке точнее, чем по звуку, но кто их говорит — мужчина или женщина — часто "
                 "неясно. Рекомендуется «Только текст»: перевод показывается на месте английской надписи, а звук в "
                 "этом месте остаётся оригинальным. «Нейтральный голос» озвучивает их голосом дорожки по умолчанию "
                 "(и говорит текст титра там, где распознаватель расслышал его криво). Если перевод надписей "
                 "выключен, «Только текст» работает как нейтральный голос"),
    Setting(("dub", "interjections"), "Короткие выкрики («Yeah!», «Go, go!»)", "choice", "Озвучка",
            {"Озвучивать, кроме выкриков поверх чужой речи (рекомендуется)": "overlap",
             "Не озвучивать и в быстром обмене репликами": "dense", "Озвучивать все": "keep",
             "Не озвучивать никакие": "all"},
            info="Выкрик поверх чужой речи в основную дорожку не помещается: его говорит отдельный слой выкриков "
                 "(ниже), если он включён"),
    Setting(("fill", "enabled"), "Второй проход распознавания там, где ничего не услышано", "bool", "Распознавание",
            info="Whisper ещё раз слушает отрезки, где есть речь, но слов не распознано (крики под музыку и шум "
                 "толпы), и добавляет услышанное; эти реплики озвучиваются нейтральным голосом"),
    Setting(("on_screen", "neutral_gender"), "Нейтральный голос", "choice", "Озвучка",
            {"Мужской голос дорожки": "male", "Женский голос дорожки": "female"}),
    Setting(("on_screen", "track"), "Русский перевод надписей на экране (подписи, имена, места)", "bool", "Сведение",
            info="Отдельная дорожка субтитров «Надписи на экране», включена в плеере по умолчанию, но её можно "
                 "выключить; русский текст закрывает английскую надпись. Полные русские субтитры всех реплик — "
                 "отдельная дорожка, по умолчанию выключена"),
    Setting(("on_screen", "burn_in_when_compressing"), "При сжатии видео вшивать перевод надписей в картинку", "bool",
            "Сведение", info="Обычно не нужно: вшитый текст нельзя выключить. Включайте, только если плеер не "
                             "показывает дорожки субтитров"),
    Setting(("cast", "enabled"), "Искать состав участников в интернете", "bool", "Распознавание"),
    Setting(("voice_bank", "enabled"), "Банк голосов сезона (узнавать героев между сериями)", "bool",
            "Распознавание"),
    Setting(("llm", "model"), "Языковая модель (перевод, имена)", "choice", "Языковые модели", MODELS),
    Setting(("llm", "stages", "stress_screen"), "Модель первого отсева ударений", "choice", "Языковые модели",
            {"luna": "openai/gpt-6-luna", "Sol": "openai/gpt-6.1-sol"}),
    Setting(("translate", "proofread"), "Вычитывать перевод на ошибки (sol)", "bool", "Языковые модели"),
    Setting(("translate", "tts_profile"), "Подгонять длину перевода под темп движка", "choice", "Языковые модели",
            {"Фиксированная скорость (14 симв/с, стандарт)": None,
             "Авто по замерам движка (calibration.json)": "auto"},
            info="Авто использует измеренную скорость синтеза в слогах в секунду вместо фиксированных "
                 "14 символов в секунду",
            nullable=True),
    Setting(("voiceover", "stress_check"), "Проверять ударения (голосование языковых моделей)", "bool", "Озвучка"),
    Setting(("voiceover", "stress_proofread"), "Вычитывать ударения всей серии (sol)", "bool", "Озвучка"),
    Setting(("voiceover", "season_stress"), "Одно ударение имени на весь сезон (файл <сезон>.stress.json)", "bool",
            "Озвучка"),
    Setting(("voiceover", "listen_stress"), "Слушать ударения в дублях (имена, омографы) и переозвучивать неверные",
            "bool", "Озвучка"),
    Setting(("voiceover", "speech_check"), "Проверять речь озвучки распознаванием", "bool", "Озвучка"),
    Setting(("voiceover", "engines", "vosk", "voices", "female"), "Vosk: женский голос", "vosk_voice", "Озвучка",
            info="Выберите голос и нажмите «Послушать»"),
    Setting(("voiceover", "engines", "vosk", "voices", "male"), "Vosk: мужской голос", "vosk_voice", "Озвучка",
            info="Выберите голос и нажмите «Послушать»"),
    Setting(("voiceover", "engines", "teratts", "voices", "female"), "TeraTTS: женский голос", "voice", "Озвучка",
            info="Голос или смесь двух: ru_f1+ru_f2"),
    Setting(("voiceover", "engines", "teratts", "voices", "male"), "TeraTTS: мужской голос", "voice", "Озвучка"),
    Setting(("voiceover", "host_voice"), "Голос ведущего в дорожках Vosk и TeraTTS (TeraTTS)", "voice", "Озвучка",
            info="Пусто: ведущий говорит мужским голосом дорожки. В дорожке героев у него свой голос", nullable=True),
    Setting(("voiceover", "engines", "f5", "fallback"), "ESpeech: голос людей без образца", "choice", "Озвучка",
            {"Голоса-доноры ESpeech (без TeraTTS)": "donor", "Голоса TeraTTS (выше)": "teratts",
             "Клон голоса Vosk": "vosk"}),
    Setting(("voiceover", "engines", "f5", "own_voice", "split_mixed"),
            "ESpeech: делить спикера, в котором смешались голоса, по репликам", "bool", "Озвучка",
            info="Если под одним спикером оказались разные люди, каждая реплика получает голос своего человека"),
    Setting(("voiceover", "engines", "f5", "resolve_gender_by_voice"),
            "ESpeech: голос реплики по слышимому полу (если пол героя не совпал с голосом)", "bool", "Озвучка",
            info="Реплику, которую явно сказал человек другого пола, озвучивает подходящий голос, а не голос героя"),
    Setting(("voiceover", "engines", "f5", "nfe"), "ESpeech: качество", "choice", "Озвучка",
            {"32 шага (лучше)": 32, "7 шагов (в 2 раза быстрее, на слух почти так же)": 7}),
    Setting(("mix", "subtitles"), "Вшивать русские субтитры", "bool", "Сведение"),
    Setting(("mix", "duck"), "Что приглушать под озвучкой", "choice", "Сведение",
            {"Только голоса (музыка остаётся)": "voices", "Весь звук": "all"}),
    Setting(("mix", "duck_db"), "Насколько приглушать, дБ", "number", "Сведение"),
    Setting(("mix", "rest_duck_db"), "Насколько приглушать музыку и шум под голосом, дБ", "number", "Сведение"),
    Setting(("mix", "voice_gain_db"), "Озвучка громче, дБ", "number", "Сведение"),
    Setting(("mix", "match_dynamics"), "Подстраивать громкость озвучки под интонацию оригинала", "bool", "Сведение",
            info="Озвучка следует громкости оригинала: тише при спокойной речи, громче при энергичной"),
    Setting(("mix", "loudness_lufs"), "Общая громкость серии, LUFS", "number", "Сведение",
            info="Чем выше число (ближе к 0), тем громче; -16 обычно хватает"),
    Setting(("mix", "tracks"), "Готовые видео", "choice", "Сведение",
            {"Одно видео со всеми озвучками": "combined", "Отдельное видео на каждый движок": "separate"}),
    Setting(("mix", "keep_wav"), "Хранить несжатый звук (~0,5 ГБ на серию)", "bool", "Сведение"),
    Setting(("mix", "keep_separation_cache"), "Сохранять кэш вокала после сведения (быстрая переозвучка правок)",
            "bool", "Сведение",
            info="Хранит полное разделение звука (~0,75 ГБ на час видео), чтобы после правки реплик новое сведение "
                 "шло за секунды без повторного Demucs; без этой опции остаётся только компактный вокал (~30 МБ/ч) "
                 "для проверки реплик"),
    Setting(("mix", "video", "compress"), "Сжимать видео при сборке серии (разрешение остаётся)", "bool", "Сведение"),
    Setting(("mix", "video", "target_gb"), "Размер серии, ГБ", "number", "Сведение"),
    Setting(("mix", "video", "codec"), "Кодек сжатого видео", "choice", "Сведение", VIDEO_CODECS),
    Setting(("crowd", "enabled"), "Слой выкриков: выкрики поверх чужой речи отдельным нейтральным голосом", "bool",
            "Сведение", info="Добавляется к готовому миксу тише озвучки и не глушит оригинал; "
                             "выкрики без пола говорит нейтральный голос дорожки"),
    Setting(("review",), "Список подозрительных реплик для проверки", "bool", "Сведение"),
]

FALLBACKS: dict[tuple[str, ...], Any] = {("line_gender", "enabled"): True, ("line_gender", "override"): True,
                                         ("translate", "proofread"): True,
                                         ("translate", "tts_profile"): None,
                                         ("acoustic", "enabled"): True, ("acoustic", "audio_tagger"): False,
                                         ("speaker_refine", "regroup_turns"): False,
                                         ("mix", "match_dynamics"): False, ("mix", "keep_separation_cache"): False,
                                         ("review",): True, ("ui", "engines"): ["vosk"],
                                         ("voiceover", "listen_stress"): True, ("voiceover", "season_stress"): True,
                                         ("voiceover", "parallel_cpu"): True, ("gpu", "parallel"): "auto",
                                         ("subtitles", "enabled"): True, ("subtitles", "online"): True,
                                         ("overlap_episodes",): True,
                                         ("on_screen", "voice"): "text", ("dub", "interjections"): "overlap",
                                         ("fill", "enabled"): True, ("crowd", "enabled"): True,
                                         ("on_screen", "neutral_gender"): "male", ("on_screen", "track"): True,
                                         ("on_screen", "burn_in_when_compressing"): False,
                                         ("voiceover", "engines", "f5", "fallback"): "donor",
                                         ("voiceover", "engines", "f5", "own_voice", "split_mixed"): True,
                                         ("voiceover", "engines", "f5", "resolve_gender_by_voice"): True}


def teratts_styles() -> set[str]:
    """Voices of the downloaded TeraTTS model (its ``styles`` folders); the usual ones if not downloaded."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    found = {p.name for p in hub.glob("models--TeraSpace--TeraTTSv2/snapshots/*/styles/*") if p.is_dir()}
    return found or {part for voice in TERATTS_VOICES for part in voice.split("+")}


def vosk_speaker_names(config_path: Path = VOSK_CONFIG) -> dict[int, str]:
    """Voice number -> name from the model's ``speaker_id_map``; empty if the model is not there."""
    try:
        mapping = json.loads(config_path.read_text(encoding="utf-8"))["speaker_id_map"]
        return {int(number): str(name) for name, number in mapping.items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def vosk_voice_choices(gender: str, config_path: Path = VOSK_CONFIG) -> list[tuple[str, int]]:
    """(label, number) of the Vosk voices, like ``49 · Trofimova Ekaterina (жен.)``; the voices of ``gender``
    ("female" or "male") first, then the ones without a gender, then the others. Plain numbers without the model."""
    names = vosk_speaker_names(config_path)

    def mark(number: int) -> str:
        return "" if number in VOSK_NO_GENDER else (" (жен.)" if number in VOSK_FEMALE else " (муж.)")

    def rank(number: int) -> int:
        if number in VOSK_NO_GENDER:
            return 1
        return 0 if (number in VOSK_FEMALE) == (gender == "female") else 2

    numbers = sorted(names) if names else list(range(VOSK_SPEAKERS))
    numbers.sort(key=lambda number: (rank(number), number))
    return [(f"{n} · {names[n].replace('_', ' ').title()}{mark(n)}" if n in names else f"{n}", n) for n in numbers]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def get(config: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = config
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return FALLBACKS.get(path)
        node = node[key]
    return node


def put(config: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node = config
    for key in path[:-1]:
        if not isinstance(node.get(key), dict):
            node[key] = {}
        node = node[key]
    node[path[-1]] = value


def drop(config: dict[str, Any], path: tuple[str, ...]) -> None:
    """Remove a key and the dicts it leaves empty."""
    trail, node = [], config
    for key in path[:-1]:
        if not isinstance(node.get(key), dict):
            return
        trail.append((node, key))
        node = node[key]
    node.pop(path[-1], None)
    for parent, key in reversed(trail):
        if parent[key]:
            break
        del parent[key]


def to_form(setting: Setting, value: Any) -> Any:
    """A config value as the form shows it."""
    if setting.kind == "choice":
        return next((label for label, v in setting.choices.items() if v == value), None)
    if setting.kind == "engines":
        return [label for label, v in setting.choices.items() if v in (value or [])]
    if setting.kind in ("text", "folder", "voice"):
        return "" if value is None else str(value)
    return value


def from_form(setting: Setting, value: Any) -> Any:
    """A form value as the config stores it; ``ValueError`` with a message for the page."""
    if setting.kind == "choice":
        if value not in setting.choices:
            raise ValueError(f"«{setting.label}»: выберите вариант из списка")
        return setting.choices[value]
    if setting.kind == "engines":
        return [setting.choices[label] for label in value or [] if label in setting.choices]
    if setting.kind == "bool":
        return bool(value)
    if setting.kind in ("number", "integer", "vosk_voice"):
        if value is None or value == "":
            raise ValueError(f"«{setting.label}»: введите число")
        number = float(value)
        if setting.kind == "number":
            return number
        if number != int(number):
            raise ValueError(f"«{setting.label}»: нужно целое число")
        if setting.kind == "vosk_voice" and not 0 <= number < VOSK_SPEAKERS:
            raise ValueError(f"«{setting.label}»: номер голоса Vosk от 0 до {VOSK_SPEAKERS - 1}")
        return int(number)
    text = str(value or "").strip()
    if setting.kind == "voice":
        known = teratts_styles()
        if not text and setting.nullable:
            return None
        parts = text.split("+") if text else []
        if not parts or len(parts) > 2 or any(part not in known for part in parts):
            raise ValueError(f"«{setting.label}»: голос TeraTTS ({', '.join(sorted(known))}) или смесь двух через +")
    if not text and setting.nullable:
        return None
    return text


def form_values(config: dict[str, Any]) -> list[Any]:
    return [to_form(s, get(config, s.path)) for s in SETTINGS]


def save(values: list[Any], defaults_path: Path = DEFAULTS, local_path: Path = LOCAL,
         only: list[Setting] | None = None) -> tuple[int, list[str]]:
    """Write the form into the local file: (values that differ from the defaults, warnings).

    ``values`` follow ``SETTINGS``, or ``only`` (a part of it: the other settings stay as they are).
    Raises ``SettingsError`` (nothing written) when a value is not valid."""
    defaults, local = read_json(defaults_path), read_json(local_path)
    parsed, problems = [], []
    for setting, value in zip(only or SETTINGS, values):
        try:
            parsed.append((setting, from_form(setting, value)))
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise SettingsError(problems)
    own, warnings = 0, []
    for setting, value in parsed:
        if value == get(defaults, setting.path):
            drop(local, setting.path)
        else:
            put(local, setting.path, value)
            own += 1
        if setting.kind == "folder" and value and not _folder(str(value)).is_dir():
            warnings.append(f"«{setting.label}»: папки {value} сейчас нет (диск не подключён?), сохранено как есть")
    _write(local_path, local)
    return own, warnings


def reset(local_path: Path = LOCAL) -> None:
    """Back to ``stt_config.json``: the page's keys leave the local file, other personal keys stay."""
    local = read_json(local_path)
    for setting in SETTINGS:
        drop(local, setting.path)
    if local_path.is_file():
        _write(local_path, local)


def _folder(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _write(local_path: Path, local: dict[str, Any]) -> None:
    """The local file, the previous version kept as ``.bak`` (personal settings are not in git)."""
    if local_path.is_file():
        shutil.copyfile(local_path, local_path.with_name(local_path.name + ".bak"))
    write_text_atomic(local_path, json.dumps(local, ensure_ascii=False, indent=2) + "\n")
