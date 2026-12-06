"""Subtitle editing helpers and the check-and-edit tab."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

from ui import seasons
from ui.app_paths import ENGINES, _episode, _root, _season_root
from ui.line_preview import VOICE_KIND_RU

SHOW = ["Все реплики", "Для проверки", "С правками", "Не влезают по времени"]
GENDER_RU = {"Мужской": "male", "Женский": "female"}
FIT_MARK = {"ok": "", "fast": "быстро", "limit": "на пределе", "over": "не влезет"}
PREVIEW_ENGINES = {"ESpeech (голоса героев)": "f5", "TeraTTS": "teratts", "Vosk": "vosk"}
ENGINE_RU = {engine: label.split(" (")[0] for label, engine in PREVIEW_ENGINES.items()}
SOURCE_KINDS = ("bank", "own", "subcluster")  # voices worth naming whose they are
STALE_MARK = "в последней озвучке"  # a saved speaker / gender fix may give the line another voice at the next dub


def list_episodes(out_root: str) -> list[str]:
    """Episode folders with a translation (lines to check and edit)."""
    return sorted(p.parent.name for p in _root(out_root).glob("*/subs.ru.json"))


def list_reviewed(out_root: str) -> list[str]:
    return sorted(p.parent.name for p in _root(out_root).glob("*/review.json"))


def _review(folder: Path) -> dict[int, dict[str, Any]]:
    path = folder / "review.json"
    return {int(i["line"]): i for i in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}


def _corrections(folder: Path) -> dict[str, Any]:
    path = folder / "corrections.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fixes(folder: Path) -> dict[int, dict[str, Any]]:
    """The correction of each line by its number, whatever key it is saved under (a line number, a
    ``"t:<start>-<end>"`` time or a fix whose ``"_anchor"`` moved): ``stt.subtitle_edit.fixes_by_line``."""
    from stt.subtitle_edit import fixes_by_line

    corrections = _corrections(folder)
    if not corrections:
        return {}
    records = json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))
    return fixes_by_line(records, corrections)


def review_note(item: dict[str, Any] | None) -> str:
    if not item:
        return ""
    what = item.get("heard") and f"слышно {item['heard']}" or ""
    if item.get("sounds_like"):
        what = (what + "; " if what else "") + f"похоже на {item['sounds_like']}"
    if item.get("note"):
        what = (what + "; " if what else "") + item["note"]
    return what


def voice_badge(assignment: Mapping[str, Any] | None, detail: bool = False) -> str:
    """Where a line's voice came from (``voice_assignment`` of the dubbing script) in a word or two; "" when it is
    not known. ``detail``: the longer form of the opened line (whose voice a reassigned line took, a donor picked for
    this line alone)."""
    if not isinstance(assignment, Mapping):
        return ""
    kind = str(assignment.get("kind") or "")
    label = VOICE_KIND_RU.get(kind, "")
    if not detail or not label:
        return label
    source = str(assignment.get("source_id") or "").strip()
    if kind == "reassign" and source:
        return f"герой: {source}"
    if kind == "donor_twin" and assignment.get("scope") == "line":
        return "донор (реплика)"
    return label


def _time_key(start: Any, end: Any) -> tuple[int, int]:
    """``(start_ms, end_ms)`` of a line as ``stt.dub`` keys it (rounded to whole milliseconds)."""
    from stt.dub import cue_key

    return cue_key({"start": start, "end": end})


def script_engine(folder: Path, engines: list[str] | None = None) -> str:
    """The first of ``engines`` (default: all, ESpeech first) the episode has a dubbing script of
    (``dub.ru.<engine>.json``), else ``"f5"``."""
    return next((e for e in engines or list(ENGINE_RU) if (folder / f"dub.ru.{e}.json").is_file()), "f5")


def _dub_assignments(folder: Path, engine: str) -> tuple[dict[tuple[int, int], dict[str, Any]],
                                                         dict[int, dict[str, Any]]]:
    """``voice_assignment`` of the lines of ``dub.ru.<engine>.json`` by ``(start, end)`` in milliseconds and by line
    number (``source_index``: the script renumbers). No script, an unreadable one or an old one without
    ``voice_assignment``: empty."""
    by_time: dict[tuple[int, int], dict[str, Any]] = {}
    by_line: dict[int, dict[str, Any]] = {}
    path = folder / f"dub.ru.{engine}.json"
    if not path.is_file():
        return by_time, by_line
    try:
        records = json.loads(path.read_text(encoding="utf-8-sig"))
        for record in records if isinstance(records, list) else []:
            assignment = record.get("voice_assignment") if isinstance(record, dict) else None
            if not isinstance(assignment, dict):
                continue
            if record.get("start") is not None and record.get("end") is not None:
                by_time.setdefault(_time_key(record["start"], record["end"]), assignment)
            number = record.get("source_index", record.get("index"))
            if number is not None:
                by_line.setdefault(int(number), assignment)
    except (OSError, ValueError, TypeError):
        return {}, {}
    return by_time, by_line


def line_voice_assignments(folder: Path, engine: str = "f5") -> dict[tuple[int, int], dict[str, Any]]:
    """``{(start_ms, end_ms): voice_assignment}`` of the lines voiced by ``engine`` (``dub.ru.<engine>.json``)."""
    return _dub_assignments(folder, engine)[0]


def line_voice_assignment(folder: Path, index: int, start: float, end: float,
                          engine: str = "f5") -> dict[str, Any] | None:
    """``voice_assignment`` of one line: found by its time, else by its number (a line moved by a correction)."""
    by_time, by_line = _dub_assignments(folder, engine)
    return by_time.get(_time_key(start, end)) or by_line.get(int(index))


def voice_note(folder: Path, index: int, start: float, end: float, engine: str = "f5") -> str:
    """``Голос (ESpeech): **подкластер** (S23@612340)`` for the opened line; "" while the episode has no dubbing
    script of ``engine`` (or an old one that does not say where voices came from)."""
    assignment = line_voice_assignment(folder, index, start, end, engine)
    badge = voice_badge(assignment, detail=True)
    if not badge or assignment is None:
        return ""
    source = str(assignment.get("source_id") or "").strip()
    whose = f" ({source})" if source and assignment.get("kind") in SOURCE_KINDS else ""
    return f"Голос ({ENGINE_RU.get(engine, engine)}): **{badge}**{whose}"


def edit_rows(out_root: str, episode: str | None, show: str = SHOW[0], query: str = "") -> list[list[Any]]:
    """Rows of the line table: №, time, speaker, gender, text, fit, the correction, what was heard. The columns are
    fixed (other code reads them by position); where a line's voice came from is shown when the line is opened
    (`voice_note`)."""
    from stt.subtitle_edit import _policy, current_lines, fit

    if not episode:
        return []
    folder = _episode(out_root, episode)
    review, fixed, policy = _review(folder), _fixes(folder), _policy()
    rows = []
    for line in current_lines(folder):
        verdict = fit(line.text, line.window_ms, policy).verdict
        fix = fixed.get(line.index)
        if (show == SHOW[1] and line.index not in review) or (show == SHOW[2] and not fix) \
                or (show == SHOW[3] and verdict != "over"):
            continue
        if query and query.lower() not in f"{line.text} {line.text_en} {line.speaker_name}".lower():
            continue
        # a sound description without text ("non_speech") is "не озвучивать" too, as in the Subtitle Edit file
        gender = "не озвучивать" if line.skip else {"female": "жен", "male": "муж"}.get(line.gender, "?")
        rows.append([line.index, _clock(line.start), line.speaker_name, gender, line.text, FIT_MARK[verdict],
                     json.dumps(fix, ensure_ascii=False) if fix else "", review_note(review.get(line.index))])
    return rows


def _clock(ms: int) -> str:
    seconds = ms // 1000
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def line_audio(out_root: str, episode: str, line: int, engines: list[str]) -> tuple[Any, Any, str]:
    """(original, voice-over) clips of a line as (rate, samples), and its text. The voice-over is the line's own take
    in the finished voice-over when one is on disk (``ui.line_preview.line_clip``), else cut from the track. The text
    names the voice of the engine that is played (no voice-over on disk: of the first engine with a script)."""
    import soundfile as sf

    from ui.line_preview import line_clip, merged_line_segment

    folder = _episode(out_root, episode)
    records = {r["index"]: r for r in json.loads((folder / "subs.ru.json").read_text(encoding="utf-8"))}
    record = records.get(int(line))
    if record is None:
        return None, None, "Нет такой реплики."
    source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    offset = float(source.get("start") or 0.0)
    start, end = record["start"] / 1000 - 0.5, record["end"] / 1000 + 1.0
    audio, rate = sf.read(str(folder / "audio.wav"), dtype="float32")
    original = (rate, audio[max(0, int((start - offset) * rate)):max(0, int((end - offset) * rate))])
    dub = None
    order = engines or ["f5", "teratts", "vosk"]
    played: str | None = None  # the engine whose voice-over is heard
    for engine in order:
        clip = line_clip(folder, int(line), engine)
        if clip is not None:
            samples, sr = sf.read(str(clip), dtype="float32")
            dub, played = (sr, samples), engine
            break
    for engine in [] if dub is not None else order:
        track = folder / f"voiceover.{engine}" / "export" / "track.wav"
        if track.exists():
            info = sf.info(str(track))
            samples, sr = sf.read(str(track), dtype="float32", start=int(max(0.0, start) * info.samplerate),
                                  stop=int((end + 0.5) * info.samplerate))
            dub, played = (sr, samples), engine
            break
    for engine in [] if dub is not None else order:
        seg = merged_line_segment(folder, int(line), engine)
        if seg is not None:
            dub, played = seg, engine
            break
    english = " ".join(record.get("text_en") or [])
    voice = voice_note(folder, int(line), record["start"], record["end"],
                       engine=played or script_engine(folder, order))
    return original, dub, f"**{line}** · {record.get('speaker_name') or record.get('speaker')}\n\n" \
                          f"EN: {english}\n\nRU: {' '.join(record['text'])}" + (f"\n\n{voice}" if voice else "")


def speaker_choices(out_root: str, episode: str) -> list[str]:
    if not episode:
        return []
    speakers = json.loads((_episode(out_root, episode) / "speakers.json").read_text(encoding="utf-8"))
    return [f"{s['id']}: {s.get('name') or s.get('label_ru') or '?'} ({s.get('gender')})"
            for s in speakers if s.get("cues")]


def line_form(out_root: str, episode: str, line: int) -> tuple[str, str, str | None, str, bool, str]:
    """(text, fit, speaker choice, gender, not voiced, hint) of a line as it will be voiced. The hint names the
    line's voice in the episode's dubbing script (`script_engine`); after a saved speaker / gender correction that
    voice is marked as the one of the last voice-over (`STALE_MARK`): the next one may pick another."""
    from stt.subtitle_edit import current_lines, fit

    folder = _episode(out_root, episode)
    current = next(ln for ln in current_lines(folder) if ln.index == int(line))
    choice = next((c for c in speaker_choices(out_root, episode) if c.split(":")[0] == current.speaker), None)
    note = review_note(_review(folder).get(current.index))
    hint = f"Подозрение: {note}." if note else ""
    if current.non_speech:
        hint += (" Это описание звука без слов: реплика не озвучивается, остаётся оригинальный звук."
                 " Чтобы озвучить её, напишите текст.")
    fix = _fixes(folder).get(current.index)
    if fix:
        hint += f" Уже исправлено: `{json.dumps(fix, ensure_ascii=False)}`."
    voice = voice_note(folder, current.index, current.start, current.end, engine=script_engine(folder))
    if voice:
        hint += f" {voice}" + (f" ({STALE_MARK})." if fix and ("speaker" in fix or "gender" in fix) else ".")
    return (current.text, fit(current.text, current.window_ms).text, choice,
            "Женский" if current.gender == "female" else "Мужской", current.skip, hint.strip())


def line_times(out_root: str, episode: str, line: int) -> tuple[float, float]:
    """(start, end) of a line in seconds, as it will be voiced (a time correction applied)."""
    from stt.subtitle_edit import current_lines

    current = next(ln for ln in current_lines(_episode(out_root, episode)) if ln.index == int(line))
    return current.start / 1000, current.end / 1000


def _ms(seconds: Any) -> int | None:
    """Seconds typed in the form as whole milliseconds (``None``: empty)."""
    return None if seconds is None or seconds == "" else int(round(float(seconds) * 1000))


def _window(current: Any, start: Any = None, end: Any = None) -> int:
    """The line's time for its voice, after a move to ``start`` / ``end`` seconds (if given)."""
    from stt.subtitle_edit import _moved_window

    new_start, new_end = _ms(start), _ms(end)
    if new_start is None or new_end is None or (new_start == current.start and new_end == current.end):
        return int(current.window_ms)
    return _moved_window(current, new_start, new_end) if new_end > new_start else 1


def fit_text(out_root: str, episode: str, line: Any, text: str, start: Any = None, end: Any = None) -> str:
    from stt.subtitle_edit import current_lines, fit

    if not episode or line is None or not text:
        return ""
    current = next((ln for ln in current_lines(_episode(out_root, episode)) if ln.index == int(line)), None)
    if current is None:
        return ""
    new_start, new_end = _ms(start), _ms(end)
    if new_start is not None and new_end is not None and new_end <= new_start:
        return "⚠ Конец реплики должен быть позже начала."
    return fit(text, _window(current, start, end)).text


def speaker_sample(out_root: str, episode: str, choice: str | None) -> Any:
    """A voice sample of a speaker: the season's voice clip, else their longest line in the episode."""
    import soundfile as sf

    from stt.voice_bank import same_person

    if not episode or not choice:
        return None
    folder = _episode(out_root, episode)
    sid = choice.split(":")[0]
    card = next((s for s in json.loads((folder / "speakers.json").read_text(encoding="utf-8")) if s["id"] == sid), None)
    if card is None:
        return None
    for index in [*folder.parent.glob("*.references/references.json"),
                  *_season_root(out_root).glob("*.references/references.json")]:
        ref = next((r for r in json.loads(index.read_text(encoding="utf-8"))
                    if card.get("name") and same_person(r["name"], card["name"])), None)
        if ref and (index.parent / ref["wav"]).exists():
            return str(index.parent / ref["wav"])
    records = [r for r in json.loads((folder / "subs.ru.json").read_text(encoding="utf-8")) if r.get("speaker") == sid]
    if not records:
        return None
    longest = max(records, key=lambda r: min(r["end"] - r["start"], 8000))
    offset = float(json.loads((folder / "source.json").read_text(encoding="utf-8")).get("start") or 0.0)
    info = sf.info(str(folder / "audio.wav"))
    begin = max(0.0, longest["start"] / 1000 - offset)
    samples, rate = sf.read(str(folder / "audio.wav"), dtype="float32", start=int(begin * info.samplerate),
                            stop=int((begin + min(longest["end"] - longest["start"], 8000) / 1000) * info.samplerate))
    return rate, samples


def save_line(out_root: str, episode: str, line: Any, text: str, choice: str | None, gender: str,
              skip: bool, start: Any = None, end: Any = None) -> str:
    """The line as edited in the form -> corrections.json (only what differs from the translation).
    ``start`` / ``end``: the line's time in seconds (rounded to ms; empty keeps it)."""
    from stt import subtitle_edit

    if not episode or line is None:
        return "Выберите серию и реплику."
    folder = _episode(out_root, episode)
    try:
        found = subtitle_edit.set_line(folder, int(line), text=text, speaker=choice.split(":")[0] if choice else None,
                                       gender=GENDER_RU.get(gender), skip=skip, start=_ms(start), end=_ms(end))
    except (ValueError, TypeError) as error:
        return f"Не сохранено: {error}"
    if not found:
        return f"Реплика {int(line)}: ничего не изменилось."
    change = found[0]
    warn = f"\n\n⚠ {change.fit.text}" if change.fit and change.fit.verdict == "over" else ""
    return (f"Реплика {int(line)}: {'; '.join(change.what)}. Правок в серии: {len(_corrections(folder))}. "
            f"Когда закончите, нажмите «Переозвучить изменённое».{warn}")


def default_preview_engine(out_root: str, episode: str | None) -> str:
    """The first engine the episode is voiced with (its voice-over folder has a take list), else ESpeech."""
    if episode:
        folder = _episode(out_root, episode)
        for label, engine in PREVIEW_ENGINES.items():
            if (folder / f"voiceover.{engine}" / "durations0.json").exists():
                return label
    return next(iter(PREVIEW_ENGINES))


def preview_edit(out_root: str, episode: str, line: Any, text: str, choice: str | None, gender: str,
                 engine_label: str, start: Any = None, end: Any = None) -> tuple[Any, str]:
    """▶ Послушать правку: the line as edited in the form (text, stress, speaker, gender), voiced alone at once."""
    import soundfile as sf

    from stt.subtitle_edit import current_lines
    from ui.line_preview import preview_line

    if not episode or line is None:
        return None, "Выберите серию и реплику."
    folder = _episode(out_root, episode)
    current = next((ln for ln in current_lines(folder) if ln.index == int(line)), None)
    if current is None:
        return None, "Нет такой реплики."
    try:
        window = _window(current, start, end)
        speaker = choice.split(":")[0] if choice else current.speaker
        wav, message = preview_line(folder, int(line), text or current.text, speaker,
                                    GENDER_RU.get(gender, current.gender), PREVIEW_ENGINES.get(engine_label, "f5"),
                                    window_ms=window)
        if wav is None:
            return None, f"❌ {message}"
        samples, rate = sf.read(str(wav), dtype="float32")
    except Exception as error:  # noqa: BLE001 - shown to the person, details in the log
        return None, f"❌ Не получилось озвучить реплику: {error}"
    return (rate, samples), f"▶ {message} Правка ещё не сохранена в серии, пока вы не нажмёте «Сохранить правку»."


def undo_line(out_root: str, episode: str, line: Any) -> str:
    from stt import subtitle_edit

    if not episode or line is None:
        return "Выберите серию и реплику."
    subtitle_edit.reset_line(_episode(out_root, episode), int(line))
    return f"Реплика {int(line)}: правка убрана, будет как в переводе."


def export_subtitles(out_root: str, episode: str, kind: str, scope: str) -> tuple[str | None, str]:
    """The episode's lines as a file for Subtitle Edit (ASS) or any editor (SRT)."""
    from stt import subtitle_edit

    if not episode:
        return None, "Выберите серию."
    folder = _episode(out_root, episode)
    review = scope != "Вся серия"
    if review and not (folder / "review.json").exists():
        return None, "У этой серии нет списка для проверки."
    srt = kind.startswith("SRT")
    out = folder / "edit" / f"{episode}.ru{'.review' if review else ''}{'.srt' if srt else '.ass'}"
    (subtitle_edit.export_srt if srt else subtitle_edit.export_ass)(folder, out, review=review)
    return str(out), f"Готово: `{out.name}`. Скачайте, поправьте и загрузите обратно ниже."


def import_rows(out_root: str, episode: str, path: str | None) -> tuple[list[list[Any]], str]:
    """What an edited file changes (nothing written yet)."""
    from stt import subtitle_edit

    if not episode or not path:
        return [], "Выберите серию и файл."
    found, warnings = subtitle_edit.changes(_episode(out_root, episode), subtitle_edit.read_edited(Path(path)))
    rows = [[c.index, c.time, "; ".join(c.what), FIT_MARK[c.fit.verdict] if c.fit else ""] for c in found]
    text = f"Изменённых реплик: {len(found)}." if found else "Отличий от текущих реплик нет."
    if warnings:
        text += "\n\nНе применится:\n" + "\n".join(f"- {w}" for w in warnings)
    return rows, text


def import_apply(out_root: str, episode: str, path: str | None) -> str:
    from stt import subtitle_edit

    if not episode or not path:
        return "Выберите серию и файл."
    folder = _episode(out_root, episode)
    found, warnings = subtitle_edit.changes(folder, subtitle_edit.read_edited(Path(path)))
    if not found:
        return "Отличий от текущих реплик нет: ничего не записано."
    subtitle_edit.apply(folder, found)
    over = sum(1 for c in found if c.fit and c.fit.verdict == "over")
    return (f"Записано правок: {len(found)} (`corrections.json`)." + (f" Не влезут по времени: {over}." if over else "")
            + (f" Пропущено: {len(warnings)}." if warnings else "") + " Нажмите «Переозвучить изменённое».")


@dataclass
class Tab:
    note: Any
    reload: Callable[..., Any]
    inputs: list[Any]
    outputs: list[Any]


def build(out_root: Any, revoice: Callable[..., str], log: Any) -> Tab:
    """Build the editing tab and expose its season-change binding."""
    with gr.Tab("Проверка и правка реплик"):
        note = gr.Markdown(seasons.NO_SEASON_NOTE)
        gr.Markdown("Здесь можно поправить русские реплики серии: текст, говорящего, пол голоса или "
                    "«не озвучивать». Правки копятся в `corrections.json` серии; кнопка «Переозвучить "
                    "изменённое» заново озвучит только изменённые реплики (остальные берутся готовыми), "
                    "серия пересоберётся за минуты. Ударение: `+` перед ударной гласной (`зам+ок`). "
                    "Подробно: вкладка «Справка».")
        with gr.Row():
            edit_episode = gr.Dropdown(label="Серия", choices=[], scale=4)
            edit_refresh = gr.Button("Обновить", scale=1)
        with gr.Row():
            edit_show = gr.Radio(SHOW, value=SHOW[1], label="Показать", scale=3)
            edit_query = gr.Textbox(label="Поиск по тексту или имени", scale=2)
        edit_table = gr.Dataframe(
            headers=["№", "Время", "Говорящий", "Пол", "Текст", "Длина", "Правка", "Подозрение"],
            label="Реплики (нажмите на строку, чтобы открыть её)", interactive=False, wrap=True, max_height=420)
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                line_no = gr.Number(label="Реплика №", precision=0, interactive=False)
                line_text = gr.Markdown()
                with gr.Row():
                    original_audio = gr.Audio(label="Оригинал", interactive=False)
                    dub_audio = gr.Audio(label="Озвучка сейчас", interactive=False)
            with gr.Column(scale=3):
                line_hint = gr.Markdown()
                edit_text = gr.Textbox(label="Русский текст", lines=2)
                edit_fit = gr.Markdown()
                with gr.Row():
                    edit_speaker = gr.Dropdown(label="Говорящий", choices=[], scale=3)
                    edit_gender = gr.Radio(list(GENDER_RU), label="Пол голоса", scale=2)
                with gr.Row():
                    edit_start = gr.Number(label="Начало (с)", step=0.05, precision=3, minimum=0)
                    edit_end = gr.Number(label="Конец (с)", step=0.05, precision=3, minimum=0)
                sample_audio = gr.Audio(label="Голос выбранного говорящего", interactive=False)
                edit_skip = gr.Checkbox(label="Не озвучивать эту реплику (останется оригинал)")
                with gr.Row():
                    save_button_line = gr.Button("Сохранить правку", variant="primary")
                    preview_button_line = gr.Button("▶ Послушать правку")
                    undo_button_line = gr.Button("Убрать правку")
                preview_engine = gr.Radio(list(PREVIEW_ENGINES), value=next(iter(PREVIEW_ENGINES)),
                                          label="Движок для прослушивания правки")
                preview_audio = gr.Audio(label="Правка (только эта реплика)", interactive=False)
                preview_status = gr.Markdown()
        with gr.Accordion("Правка в Subtitle Edit (или другом редакторе субтитров)", open=False):
            gr.Markdown("1. Скачайте реплики. **ASS** - для Subtitle Edit: говорящий в колонке «Актёр», пол - "
                        "стиль «Мужской» / «Женский», стиль «Не озвучивать» убирает реплику из озвучки. "
                        "**SRT** - для любого редактора: только текст и имя в начале `[Имя] текст`.\n"
                        "2. Поправьте реплики. Колонку «Эффект» (номер реплики) не меняйте и новые реплики не "
                        "добавляйте: они сверяются с серией по номеру (в SRT - по времени). Время в ASS можно "
                        "сдвигать: если поменялось только время, озвучка переставится без новой озвучки.\n"
                        "3. Загрузите исправленный файл, нажмите «Показать изменения», проверьте список и "
                        "нажмите «Записать правки», затем «Переозвучить изменённое».")
            with gr.Row():
                export_kind = gr.Radio(["ASS (Subtitle Edit: говорящий и пол)", "SRT (текст и [Имя])"],
                                       value="ASS (Subtitle Edit: говорящий и пол)", label="Формат", scale=3)
                export_scope = gr.Radio(["Вся серия", "Только для проверки"], value="Вся серия", label="Что",
                                        scale=2)
                export_button = gr.Button("Скачать реплики", scale=1)
            export_out = gr.File(label="Файл для правки", interactive=False)
            import_file = gr.File(label="Исправленный файл (.ass или .srt)", file_types=[".ass", ".srt"],
                                  type="filepath")
            with gr.Row():
                import_preview = gr.Button("Показать изменения")
                import_button = gr.Button("Записать правки", variant="primary")
            import_table = gr.Dataframe(headers=["№", "Время", "Что изменится", "Длина"], interactive=False,
                                        wrap=True)
        with gr.Row():
            review_engines = gr.CheckboxGroup(label="Переозвучить движками (пусто: уже готовые)",
                                              choices=list(ENGINES), value=[], scale=3)
            revoice_button = gr.Button("Переозвучить изменённое", variant="primary", scale=1)
        edit_message = gr.Markdown()

        def load_episodes(root: str, episode: str | None, show: str, query: str) -> tuple[Any, Any, Any]:
            episodes = list_episodes(root)
            episode = episode if episode in episodes else (episodes[0] if episodes else None)
            return (gr.update(choices=episodes, value=episode), gr.update(value=edit_rows(root, episode, show, query)),
                    gr.update(choices=speaker_choices(root, episode), value=None))

        def refresh_episodes(root: str, episode: str | None, show: str, query: str) -> tuple[Any, ...]:
            """The "Обновить" button: the lists again, and a line saying what was found."""
            found = load_episodes(root, episode, show, query)
            count = len(found[0]["choices"])
            return (*found, f"Серий с переводом: {count}." if count else
                    "Переведённых серий в папке результатов пока нет: сначала запустите обработку.")

        def pick_line(root: str, episode: str, show: str, query: str, engines: list[str],
                      evt: gr.SelectData) -> tuple[Any, ...]:
            rows = edit_rows(root, episode, show, query)
            line = rows[evt.index[0]][0] if rows and evt.index[0] < len(rows) else None
            if line is None:
                return (None, "", None, None, "", "", "", None, None, False, None, None, None, "")
            try:
                original, dub, info = line_audio(root, episode, line, [ENGINES[e] for e in engines])
                text, fit_note, choice, gender, skip, hint = line_form(root, episode, line)
                start, end = line_times(root, episode, line)
            except Exception as error:  # noqa: BLE001 - shown to the person, details in the log
                log.exception("opening line %s", line)
                return (line, f"❌ Не получилось открыть реплику {line}: {error}", None, None, "", "", "", None, None,
                        False, None, None, None, "")
            return line, info, original, dub, hint, text, fit_note, choice, gender, skip, start, end, None, ""

        def saved(root: str, episode: str, show: str, query: str, message: str) -> tuple[str, Any]:
            return message, gr.update(value=edit_rows(root, episode, show, query))

        listing = [out_root, edit_episode, edit_show, edit_query]
        edit_refresh.click(refresh_episodes, listing, [edit_episode, edit_table, edit_speaker, edit_message])
        edit_episode.change(load_episodes, listing, [edit_episode, edit_table, edit_speaker])
        edit_episode.change(default_preview_engine, [out_root, edit_episode], preview_engine)
        edit_show.change(lambda r, e, sh, q: gr.update(value=edit_rows(r, e, sh, q)), listing, edit_table)
        edit_query.submit(lambda r, e, sh, q: gr.update(value=edit_rows(r, e, sh, q)), listing, edit_table)
        edit_table.select(pick_line, [*listing, review_engines],
                          [line_no, line_text, original_audio, dub_audio, line_hint, edit_text, edit_fit,
                           edit_speaker, edit_gender, edit_skip, edit_start, edit_end, preview_audio, preview_status])
        fit_inputs = [out_root, edit_episode, line_no, edit_text, edit_start, edit_end]
        edit_text.change(fit_text, fit_inputs, edit_fit)
        edit_start.change(fit_text, fit_inputs, edit_fit)
        edit_end.change(fit_text, fit_inputs, edit_fit)
        edit_speaker.change(speaker_sample, [out_root, edit_episode, edit_speaker], sample_audio)
        save_button_line.click(
            lambda r, e, sh, q, n, t, who, g, sk, a, b: saved(r, e, sh, q, save_line(r, e, n, t, who, g, sk, a, b)),
            [*listing, line_no, edit_text, edit_speaker, edit_gender, edit_skip, edit_start, edit_end],
            [edit_message, edit_table])
        preview_button_line.click(lambda: "⏳ Озвучиваю реплику...", None, preview_status).then(
            preview_edit, [out_root, edit_episode, line_no, edit_text, edit_speaker, edit_gender, preview_engine,
                           edit_start, edit_end], [preview_audio, preview_status])
        undo_button_line.click(lambda r, e, sh, q, n: saved(r, e, sh, q, undo_line(r, e, n)),
                               [*listing, line_no], [edit_message, edit_table])
        export_button.click(export_subtitles, [out_root, edit_episode, export_kind, export_scope],
                            [export_out, edit_message])
        import_preview.click(import_rows, [out_root, edit_episode, import_file], [import_table, edit_message])
        import_button.click(lambda r, e, sh, q, f: saved(r, e, sh, q, import_apply(r, e, f)),
                            [*listing, import_file], [edit_message, edit_table])
        revoice_button.click(revoice, [out_root, edit_episode, review_engines], edit_message)
    return Tab(note, load_episodes, listing, [edit_episode, edit_table, edit_speaker])
