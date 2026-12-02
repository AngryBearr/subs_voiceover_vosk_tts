from __future__ import annotations

import json
from pathlib import Path

from ui import dub_app


def test_job_config_applies_the_form(monkeypatch) -> None:
    monkeypatch.setattr(dub_app, "base_config", lambda: {"llm": {"model": "openai/gpt-6.1-sol", "opencode": ["openai/*"],
                                                                 "router": "openrouter"}, "voiceover": {}})
    via_api = dub_app.job_config("Быстрый: только Whisper", "Sol: лучше перевод, дороже", True, True, True, True,
                                 transport="API OpenRouter")
    assert via_api["llm"] == {"model": "openai/gpt-6.1-sol", "opencode": [], "router": "openrouter"}
    subscription = dub_app.job_config("Быстрый: только Whisper", "openai/gpt-6.1-sol", True, True, True, True,
                                      transport="Подписка (opencode)")
    assert subscription["llm"]["opencode"] == ["openai/*"] and subscription["llm"]["router"] == "openrouter"
    config = dub_app.job_config("Быстрый: только Whisper", "openai/gpt-6-luna", subtitles=False, duck_voices=False,
                                stress=False, refine=False)
    assert config["mode"] == "fast" and config["llm"]["model"] == "openai/gpt-6-luna"
    assert config["mix"]["subtitles"] is False and config["mix"]["duck"] == "all"
    assert config["voiceover"]["stress_check"] is False and config["speaker_refine"]["model"] == "none"
    assert config["voiceover"]["engines"]["f5"]["nfe"] == 32
    fast = dub_app.job_config("Быстрый: только Whisper", "openai/gpt-6-luna", True, True, True, True, f5_fast=True)
    assert fast["voiceover"]["engines"]["f5"]["nfe"] == 7


def test_videos_and_progress(tmp_path: Path) -> None:
    for name in ("b.mkv", "a.mp4", "notes.txt"):
        (tmp_path / name).write_text("")
    assert dub_app.list_videos(str(tmp_path)) == ["a.mp4", "b.mkv"]
    out = tmp_path / "out"
    stages = out / "a" / ".stages"
    stages.mkdir(parents=True)
    for mark in ("transcribe", "glossary", "dub.vosk"):
        (stages / mark).write_text("")
    log = tmp_path / "job.log"
    log.write_text("INFO stt.run: [a] speakers ...\n")
    job = dub_app.Job(files=[tmp_path / "a.mp4"], out_root=out, engines=["vosk", "teratts"],
                      config_path=tmp_path / "c.json", log_path=log, engine="vosk")
    assert dub_app.progress_view(job) == (["Серия", "Общие этапы", "Vosk", "TeraTTS"], [["a", "✔ 2 из 5", "✔ 1 из 4", "—"]])
    for mark in ("speakers", "translate", "stress", "voiceover.vosk", "check.vosk", "mix.vosk"):
        (stages / mark).write_text("")
    (out / "a" / "a.ru.vosk.mkv").write_text("")
    job.state = "готово"
    assert dub_app.progress_rows(job)[0][1:] == ["✅ готово", "✅ готово", "—"]
    assert dub_app.results_rows(job) == [["a", "Vosk", str(out / "a" / "a.ru.vosk.mkv")]]
    # one video with every voice-over, in the folder of finished videos (paths.finished/<season folder>)
    done = tmp_path / "done" / f"STT_{tmp_path.name}"
    done.mkdir(parents=True)
    (done / "a.ru.mkv").write_text("")
    (out / "a" / "a.ru.vosk.m4a").write_text("")
    job.config_path.write_text(json.dumps({"paths": {"finished": str(tmp_path / "done"), "finished_folder": "STT_{season}"}}))
    assert dub_app.results_rows(job) == [["a", "Vosk", str(done / "a.ru.mkv")]]


def test_edit_tab_rows_form_save_and_round_trip(tmp_path: Path) -> None:
    import json

    episode = tmp_path / "ep"
    episode.mkdir()
    (episode / "subs.ru.json").write_text(json.dumps([
        {"index": 19, "start": 60265, "end": 62000, "text": ["Как фамилия?"], "gender": "male", "speaker": "S01",
         "speaker_name": "Джефф", "text_en": ["Last name?"], "window_ms": 2000},
        {"index": 20, "start": 63000, "end": 63500, "text": ["Это очень длинная реплика для такого времени."],
         "gender": "male", "speaker": "S02", "speaker_name": "John Rocker", "text_en": ["Long."], "window_ms": 600}],
        ensure_ascii=False))
    (episode / "review.json").write_text(json.dumps([{"line": 19, "time": "00:01:00,265", "speaker": "Джефф",
                                                      "voice": "male", "sounds_like": "John Rocker (0.64)",
                                                      "text_ru": "Как фамилия?"}], ensure_ascii=False))
    (episode / "speakers.json").write_text(json.dumps([
        {"id": "S01", "name": "Jeff Probst", "label_ru": "Джефф", "gender": "male", "cues": 1},
        {"id": "S02", "name": "John Rocker", "gender": "male", "cues": 3}], ensure_ascii=False))
    root = str(tmp_path)
    assert dub_app.list_episodes(root) == ["ep"] and dub_app.list_reviewed(root) == ["ep"]
    assert dub_app.edit_rows(root, "ep", dub_app.SHOW[1]) == [
        [19, "00:01:00", "Джефф", "муж", "Как фамилия?", "", "", "похоже на John Rocker (0.64)"]]
    assert [r[0] for r in dub_app.edit_rows(root, "ep", dub_app.SHOW[3])] == [20]  # too long for its time
    assert [r[0] for r in dub_app.edit_rows(root, "ep", dub_app.SHOW[0], "rocker")] == [20]
    text, fit, choice, gender, skip, hint = dub_app.line_form(root, "ep", 19)
    assert (text, choice, gender, skip) == ("Как фамилия?", "S01: Jeff Probst (male)", "Мужской", False)
    assert "влезет" in fit and "похоже на John Rocker" in hint
    message = dub_app.save_line(root, "ep", 19, "Как твоя фамилия?", "S02: John Rocker (male)", "Мужской", False)
    assert "говорящий: Джефф → John Rocker" in message
    assert json.loads((episode / "corrections.json").read_text()) == {"19": {"text": "Как твоя фамилия?",
                                                                             "speaker": "S02"}}
    assert dub_app.edit_rows(root, "ep", dub_app.SHOW[2])[0][6] == '{"text": "Как твоя фамилия?", "speaker": "S02"}'
    assert "ничего не изменилось" in dub_app.save_line(root, "ep", 19, "Как твоя фамилия?",
                                                       "S02: John Rocker (male)", "Мужской", False)
    dub_app.undo_line(root, "ep", 19)
    assert json.loads((episode / "corrections.json").read_text()) == {}
    assert dub_app.speaker_choices(root, "ep") == ["S01: Jeff Probst (male)", "S02: John Rocker (male)"]
    path, _ = dub_app.export_subtitles(root, "ep", "ASS (Subtitle Edit: говорящий и пол)", "Вся серия")
    edited = Path(path).read_text(encoding="utf-8-sig").replace(",Мужской,Джефф,", ",Женский,Джефф,")
    Path(path).write_text(edited, encoding="utf-8-sig")
    rows, text = dub_app.import_rows(root, "ep", path)
    assert rows == [[19, "00:01:00", "пол: женский", ""]] and "Изменённых реплик: 1" in text
    assert "Записано правок: 1" in dub_app.import_apply(root, "ep", path)
    assert json.loads((episode / "corrections.json").read_text()) == {"19": {"gender": "female"}}


def test_status_warns_when_the_subscription_login_fails(tmp_path: Path, monkeypatch) -> None:
    log = tmp_path / "job.log"
    job = dub_app.Job(files=[], out_root=tmp_path, engines=["f5"], config_path=tmp_path / "c.json", log_path=log)
    monkeypatch.setattr(dub_app, "JOB", job)
    log.write_text("2026 INFO stt.run: [ep] asr ...\n", encoding="utf-8")
    assert dub_app.SUBSCRIPTION_WARNING not in dub_app.refresh()[0]
    log.write_text("WARNING stt.llm: LLM openai/gpt-6.1-sol via opencode failed (token expired); using openrouter\n",
                   encoding="utf-8")
    assert dub_app.SUBSCRIPTION_WARNING in dub_app.refresh()[0]


def test_status_shows_the_stop_message_and_the_paid_line(tmp_path: Path, monkeypatch) -> None:
    from ui import job_view
    from utils import llm_route

    log = tmp_path / "job.log"
    job = dub_app.Job(files=[], out_root=tmp_path, engines=["f5"], config_path=tmp_path / "c.json", log_path=log)
    monkeypatch.setattr(dub_app, "JOB", job)
    message = llm_route.stop_message(llm_route.SubscriptionDown(dub_app.SUBSCRIPTION_DOWN + ": expired"), 0.0)
    log.write_text("=== 10:00:00 f5: old run\n2026-11-23 10:00:01,000 INFO stt.run: [ep] asr ...\n"
                   f"2026-11-23 10:00:02,000 ERROR stt.run: {message}\n", encoding="utf-8")
    status = dub_app.refresh()[0]
    assert "Ничего не оплачено" in status and "API OpenRouter" in status and dub_app.SUBSCRIPTION_WARNING not in status
    assert job_view.readable_log(log.read_text(encoding="utf-8"))[-1].startswith("10:00 ❌ Ошибка: подписка (opencode)")
    log.write_text(log.read_text(encoding="utf-8") + "=== 11:00:00 f5: resumed\n"
                   "2026-11-23 11:00:01,000 WARNING stt.run: LLM paid in this run: $1.50 (3 requests: translate/x x3 $1.50)\n",
                   encoding="utf-8")
    status = dub_app.refresh()[0]
    assert "Ничего не оплачено" not in status and "💳 LLM paid in this run: $1.50" in status  # the old stop is not shown
    assert "оплачено: $1.50 (3 запросов)" in job_view.readable_log(log.read_text(encoding="utf-8"))[-1]


def test_settings_keep_only_changes_and_other_personal_keys(tmp_path: Path) -> None:
    from ui import settings

    defaults = json.loads((dub_app.REPO_ROOT / "stt_config.json").read_text(encoding="utf-8"))
    (tmp_path / "stt_config.json").write_text(json.dumps(defaults), encoding="utf-8")
    local = tmp_path / "stt_config.local.json"
    local.write_text(json.dumps({"llm": {"opencode": ["openai/*"]}, "mode": "fast"}), encoding="utf-8")
    values = settings.form_values({**defaults, "mode": "fast"})
    by_path = {s.path: n for n, s in enumerate(settings.SETTINGS)}
    assert values[by_path[("mode",)]] == "Быстрый: только Whisper"
    values[by_path[("mode",)]] = "Точный: Cohere + Whisper + LLM"  # back to the default: leaves the local file
    values[by_path[("mix", "subtitles")]] = False
    values[by_path[("voiceover", "engines", "vosk", "voices", "female")]] = 12
    own, warnings = settings.save(values, tmp_path / "stt_config.json", local)
    assert own == 2 and warnings == []
    saved = json.loads(local.read_text(encoding="utf-8"))
    assert saved["llm"]["opencode"] == ["openai/*"] and "mode" not in saved
    assert saved["mix"] == {"subtitles": False} and saved["voiceover"]["engines"]["vosk"]["voices"] == {"female": 12}
    assert (tmp_path / "stt_config.local.json.bak").exists()
    settings.reset(local)
    assert json.loads(local.read_text(encoding="utf-8")) == {"llm": {"opencode": ["openai/*"]}}


def test_settings_reject_bad_values() -> None:
    from ui import settings

    vosk = next(s for s in settings.SETTINGS if s.path[-1] == "female" and "vosk" in s.path)
    tera = next(s for s in settings.SETTINGS if s.path[-1] == "female" and "teratts" in s.path)
    for setting, value in ((vosk, 80), (vosk, 1.5), (tera, "ru_f1+nobody"), (tera, "")):
        try:
            settings.from_form(setting, value)
        except ValueError:
            continue
        raise AssertionError(f"{setting.label}: {value!r} accepted")
    assert settings.from_form(tera, "ru_f1+ru_f2") == "ru_f1+ru_f2"
    values = settings.form_values(json.loads((dub_app.REPO_ROOT / "stt_config.json").read_text(encoding="utf-8")))
    values[[s.path for s in settings.SETTINGS].index(("mix", "duck_db"))] = None
    try:
        settings.save(values, dub_app.REPO_ROOT / "stt_config.json", Path("/nonexistent/never_written.json"))
    except settings.SettingsError as exc:
        assert exc.problems == ["«Насколько приглушать, дБ»: введите число"]
    else:
        raise AssertionError("an empty number was saved")


def test_a_paid_launch_resumes_through_the_subscription(tmp_path: Path, monkeypatch) -> None:
    """Paying through OpenRouter is allowed for one launch only: "Продолжить" goes back to the subscription."""
    monkeypatch.setattr(dub_app, "base_config", lambda: {"llm": {"opencode": ["openai/*"], "router": "openrouter",
                                                                 "fallback": False}})
    paid = tmp_path / "config_1.json"
    paid.write_text(json.dumps({"llm": {"model": "openai/gpt-6.1-sol", "opencode": [], "router": "openrouter"},
                                "mode": "x"}), encoding="utf-8")
    path, note = dub_app.back_to_subscription(paid, "2")
    assert path == tmp_path / "config_2.json" and "подписку" in note
    resumed = json.loads(path.read_text(encoding="utf-8"))
    assert resumed["llm"] == {"model": "openai/gpt-6.1-sol", "opencode": ["openai/*"], "router": "openrouter",
                              "fallback": False}
    assert resumed["mode"] == "x"
    assert json.loads(paid.read_text(encoding="utf-8"))["llm"]["opencode"] == []  # the old launch's file is kept

    free = tmp_path / "config_3.json"
    free.write_text(json.dumps({"llm": {"opencode": ["openai/*"]}}), encoding="utf-8")
    assert dub_app.back_to_subscription(free, "4") == (free, "")


def test_edit_tab_shows_and_resets_a_time_keyed_correction(tmp_path: Path) -> None:
    episode = tmp_path / "ep"
    episode.mkdir()
    (episode / "subs.ru.json").write_text(json.dumps([
        {"index": 1, "start": 1000, "end": 2000, "text": ["Да."], "gender": "male", "speaker": "S01",
         "speaker_name": "Джефф", "text_en": ["Yes."], "window_ms": 1000},
        {"index": 2, "start": 3000, "end": 4000, "text": ["Нет."], "gender": "male", "speaker": "S01",
         "speaker_name": "Джефф", "text_en": ["No."], "window_ms": 1000}], ensure_ascii=False))
    (episode / "speakers.json").write_text(json.dumps([
        {"id": "S01", "name": "Jeff Probst", "label_ru": "Джефф", "gender": "male", "cues": 2}], ensure_ascii=False))
    (episode / "corrections.json").write_text(json.dumps({
        "t:3000-4000": {"gender": "female"},
        "8": {"text": "Ага.", "_anchor": {"start_ms": 1000, "end_ms": 2000}}}, ensure_ascii=False))
    root = str(tmp_path)
    rows = {r[0]: r[6] for r in dub_app.edit_rows(root, "ep", dub_app.SHOW[2])}
    assert rows == {1: '{"text": "Ага.", "_anchor": {"start_ms": 1000, "end_ms": 2000}}',
                    2: '{"gender": "female"}'}
    assert "Уже исправлено" in dub_app.line_form(root, "ep", 2)[5]
    dub_app.undo_line(root, "ep", 2)
    assert json.loads((episode / "corrections.json").read_text()) == {
        "8": {"text": "Ага.", "_anchor": {"start_ms": 1000, "end_ms": 2000}}}
    dub_app.undo_line(root, "ep", 1)
    assert json.loads((episode / "corrections.json").read_text()) == {}
