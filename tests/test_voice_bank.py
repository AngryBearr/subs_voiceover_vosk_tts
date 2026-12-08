from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from stt import voice_bank
from stt.speakers import build_prompt
from stt.voice_bank import VoiceBank, attach_matches, reference_samples, resolve, same_person


def _vec(seed: int, noise: float = 0.0, base: int | None = None) -> list[float]:
    rng = np.random.default_rng(seed)
    v = np.random.default_rng(base if base is not None else seed).standard_normal(256)
    return list(v + noise * rng.standard_normal(256))


def _speaker(sid: str, name: str | None, emb: list[float], **extra: Any) -> dict[str, Any]:
    return {"id": sid, "name": name, "label_ru": name and name.split()[0], "gender": "female",
            "speech_s": 60.0, "llm_confidence": 0.9, "embedding": emb, "cues": 10, **extra}


def _cue(start: float, end: float, speaker: str, text: str = "words", **extra: Any) -> dict[str, Any]:
    return {"start": int(start * 1000), "end": int(end * 1000), "speaker": speaker, "text": [text], **extra}


def test_same_person_spellings() -> None:
    assert same_person("Jon Misch", "John Misch") and same_person("Kelley Wentworth", "Kelly Wentworth")
    assert same_person("Baylor", "Baylor Wilson")
    assert same_person("Jon", "John Misch") and same_person("Sarah", "Sara Lacina")
    assert same_person("Zach", "Zack Smith") and same_person("Steven", "Stephen Fishbach")
    assert same_person("Spencer", "Spenser Bledsoe") and same_person("Kristin", "Kristen")
    assert same_person("Carolyn", "Caroline") and same_person("Cristian", "Christian Chavez")
    assert not same_person("Nadiya Anderson", "Natalie Anderson")  # twins
    assert not same_person("Keith Nale", "Wes Nale")


def test_reference_samples_take_solo_stretches() -> None:
    records = [_cue(0, 3, "S01"), _cue(3.2, 7, "S01"), _cue(7.1, 9, "S01"),  # 9 s solo
               _cue(10, 14, "S01", overlap=True), _cue(20, 23, "S01"), _cue(30, 31, "S02")]
    samples = reference_samples("S01", records)
    assert samples == [{"start": 0.0, "end": 9.0, "text": "words words words", "cues": 3}]


def test_bank_names_an_unnamed_cluster_and_flags_a_contradiction(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    ep1 = [_speaker("S01", "Val Collins", _vec(1)), _speaker("S02", "Julie McGee", _vec(2)),
           _speaker("S03", "Reed Kelly", _vec(3), speech_s=5.0)]  # too little speech for a print
    assert bank.add_episode("ep1", ep1, []) == 2
    bank.save()
    bank = VoiceBank.load(tmp_path / "s.voices.json")

    ep2 = [_speaker("S01", None, _vec(11, 0.3, base=1)),  # Val's voice, unnamed by the LLM
           _speaker("S02", "Missy Payne", _vec(12, 0.3, base=2)),  # Julie's voice, named otherwise
           _speaker("S03", None, _vec(13))]  # a new voice
    attach_matches(ep2, bank, "ep2")
    assert ep2[0]["voice_bank"][0]["name"] == "Val Collins" and "voice_bank" not in ep2[2]
    assert "Val Collins (0.9" in build_prompt(ep2, [])
    notes = resolve(ep2)
    assert ep2[0]["name"] == "Val Collins" and ep2[0]["name_source"] == "voice_bank"
    assert ep2[1]["name"] == "Missy Payne" and ep2[1]["voice_bank_conflict"]["bank_name"] == "Julie McGee"
    assert ep2[2]["name"] is None and len(notes) == 2

    assert bank.add_episode("ep2", ep2, []) == 2
    assert [c["bank_name"] for c in bank.data["conflicts"]] == ["Julie McGee"]
    assert bank.add_episode("ep2", ep2, []) == 2  # a re-run replaces the episode's prints
    assert len(bank.prints) == 4 and len(bank.data["conflicts"]) == 1
    assert [p["name"] for p in bank.people()][:1] == ["Val Collins"]


def test_unclear_match_names_nobody(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    twin = _vec(5)
    bank.add_episode("ep1", [_speaker("S01", "Nadiya Anderson", twin), _speaker("S02", "Natalie Anderson", twin)], [])
    ep2 = [_speaker("S01", None, _vec(6, 0.2, base=5))]
    attach_matches(ep2, bank, "ep2")
    assert len(ep2[0]["voice_bank"]) == 2
    assert resolve(ep2) == [] and ep2[0]["name"] is None
    assert voice_bank.MARGIN > 0


def test_reference_transcript_from_aligned_words(tmp_path: Path) -> None:
    import json

    words = [{"start": 0.9, "end": 1.2, "text": "Before"}, {"start": 1.0, "end": 1.4, "text": "I'm"},
             {"start": 1.5, "end": 2.0, "text": "dating"}, {"start": 7.9, "end": 8.4, "text": "after"}]
    (tmp_path / "words.json").write_text(json.dumps(words), encoding="utf-8")
    assert voice_bank._words(tmp_path, 1.1, 8.0) == "I'm dating"
    assert voice_bank._words(tmp_path / "missing", 0, 1) is None
    assert voice_bank._safe_name("Jon Misch / host") == "Jon_Misch_host"


def test_recheck_renames_a_voice_other_episodes_know_by_another_name(tmp_path: Path) -> None:
    import json

    bank = VoiceBank(tmp_path / "s.voices.json")
    for ep in ("ep2", "ep3", "ep4"):
        (tmp_path / ep).mkdir()
    (tmp_path / "ep1").mkdir()
    bank.add_episode("ep1", [_speaker("S06", "Jaclyn Schultz", _vec(21, 0.2, base=7))], [])
    for i, ep in enumerate(("ep2", "ep3", "ep4")):
        bank.add_episode(ep, [_speaker("S02", "Baylor Wilson", _vec(30 + i, 0.2, base=7))], [])
    suggestions = voice_bank.recheck(bank)
    assert [(s["episode"], s["suggested"], s["support"]) for s in suggestions] == [("ep1", "Baylor Wilson", 3)]
    (tmp_path / "ep1" / "speakers.override.json").write_text(json.dumps({"S01": {"name": "Jeff"}}))
    voice_bank.write_overrides(bank, suggestions)
    overrides = json.loads((tmp_path / "ep1" / "speakers.override.json").read_text())
    assert overrides["S01"] == {"name": "Jeff"} and overrides["S06"]["name"] == "Baylor Wilson"


def test_recheck_needs_two_other_episodes(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_speaker("S06", "Jaclyn Schultz", _vec(21, 0.2, base=7))], [])
    bank.add_episode("ep2", [_speaker("S02", "Baylor Wilson", _vec(30, 0.2, base=7))], [])
    assert voice_bank.recheck(bank) == []  # one episode against one: no majority


def test_recheck_leaves_relatives_alone(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_speaker("S02", "Nadiya Anderson", _vec(41, 0.2, base=9))], [])
    for i, ep in enumerate(("ep2", "ep3", "ep4")):
        bank.add_episode(ep, [_speaker("S05", "Natalie Anderson", _vec(50 + i, 0.2, base=9))], [])
    assert voice_bank.relatives("Nadiya Anderson", "Natalie Anderson")
    assert not voice_bank.relatives("Jon Misch", "John Misch")
    assert voice_bank.recheck(bank) == []


def test_reject_reference_remembers_the_clip(tmp_path: Path) -> None:
    import json

    index = [{"name": "Julie McGee", "episode": "ep1", "start": 1976.6, "end": 1985.1}]
    (tmp_path / "references.json").write_text(json.dumps(index))
    assert voice_bank.reject_reference(tmp_path, "Julie McGee")["start"] == 1976.6
    assert voice_bank.reject_reference(tmp_path, "Nobody") is None
    assert voice_bank.load_rejected(tmp_path) == [{"name": "Julie McGee", "episode": "ep1", "start": 1976.6}]


def test_unchanged_clip_index_keeps_its_time(tmp_path: Path) -> None:
    # a rewritten but equal references.json made every F5 episode look stale and voiced again
    import os

    index = tmp_path / "references.json"
    assert voice_bank.write_if_changed(index, "[]\n")
    os.utime(index, (1000, 1000))
    assert not voice_bank.write_if_changed(index, "[]\n")
    assert index.stat().st_mtime == 1000
    assert voice_bank.write_if_changed(index, '[{"name": "Jeff"}]\n')


def _episode(tmp_path: Path, renumbered: bool) -> Path:
    import json

    folder = tmp_path / "ep1"
    folder.mkdir()
    first = [{"id": "S01", "name": "Aaliyah Puglia", "diarizer_label": "3"},
             {"id": "S02", "name": "Devin Way", "diarizer_label": "10"}]
    (folder / "diarization.test.json").write_text(json.dumps({"turns": [
        {"speaker": "3", "start": 0.0, "end": 9.0}, {"speaker": "10", "start": 9.0, "end": 18.0}]}))
    cues = [_cue(0, 9, "S01", "aaliyah"), _cue(9, 18, "S02", "devin")]
    if renumbered:  # season voices swapped the ids and keep the first pass aside
        (folder / "speakers.before_voices.json").write_text(json.dumps(first))
        (folder / "subs.en.before_voices.json").write_text(json.dumps(cues))
        now = [{"id": "S01", "name": "Devin Way", "diarizer_label": "V:Devin", "diarizer_labels": ["10"]},
               {"id": "S02", "name": "Aaliyah Puglia", "diarizer_label": "V:Aaliyah", "diarizer_labels": ["3"]}]
        cues = [_cue(0, 9, "S02", "aaliyah"), _cue(9, 18, "S01", "devin")]
    else:
        now = first
    (folder / "speakers.json").write_text(json.dumps(now))
    (folder / "subs.en.json").write_text(json.dumps(cues))
    return folder


def test_person_is_found_by_name_after_season_voices(tmp_path: Path) -> None:
    import json

    folder = _episode(tmp_path, renumbered=True)
    # the print still says S01 (first pass), but S01 is Devin now
    ids, subs, speakers = voice_bank.locate_person(folder, "Aaliyah Puglia", "S01")
    assert (ids, subs, speakers) == ({"S02"}, "subs.en.json", "speakers.json")
    records = json.loads((folder / subs).read_text())
    assert reference_samples(ids, records)[0]["text"] == "aaliyah"
    assert voice_bank.other_voice_seconds(folder, ids, 0.0, 9.0, speakers) == 0.0
    assert voice_bank.other_voice_seconds(folder, ids, 5.0, 12.0, speakers) == 3.0


def test_person_without_a_current_card_uses_the_first_pass(tmp_path: Path) -> None:
    import json

    folder = _episode(tmp_path, renumbered=True)
    ids, subs, speakers = voice_bank.locate_person(folder, "Kristin Flickinger", "S02")
    assert (ids, subs, speakers) == ({"S02"}, "subs.en.before_voices.json", "speakers.before_voices.json")
    records = json.loads((folder / subs).read_text())
    assert reference_samples(ids, records)[0]["text"] == "devin"
    assert voice_bank.other_voice_seconds(folder, ids, 9.0, 18.0, speakers) == 0.0


def test_unrenumbered_episode_keeps_the_print_id(tmp_path: Path) -> None:
    folder = _episode(tmp_path, renumbered=False)
    assert voice_bank.locate_person(folder, "Aaliyah Puglia", "S01")[0] == {"S01"}
    assert voice_bank.locate_person(folder, "Nobody Else", "S02") == ({"S02"}, "subs.en.json", "speakers.json")


def _final_episode(tmp_path: Path) -> Path:
    """An episode after the season voices stage: S01 Richard (a season person with a print), S02 Sean (named by the
    subtitles, no print yet, 30 s of cues), S03 Dirk (subtitles, 8 s), S04 an unnamed cluster, S05 an LLM-only
    name with low confidence."""
    import json

    import soundfile as sf

    folder = tmp_path / "S01E01"
    folder.mkdir()
    cards = [
        _speaker("S01", "Richard Hatch", _vec(1), season_voice=True, name_source="llm", llm_confidence=0.2),
        {"id": "S02", "name": "Sean Kenniff", "name_source": "subtitles", "gender": "male", "speech_s": None,
         "embedding": None, "cues": 6, "season_voice": False},
        {"id": "S03", "name": "Dirk Been", "name_source": "subtitles", "gender": "male", "speech_s": None,
         "embedding": None, "cues": 2},
        _speaker("S04", None, _vec(4)),
        _speaker("S05", "Maybe Person", _vec(5), name_source="llm", llm_confidence=0.3),
    ]
    cues = [_cue(2 * k, 2 * k + 1.9, "S01") for k in range(15)]  # 28.5 s
    cues += [_cue(40 + 6 * k, 45 + 6 * k, "S02") for k in range(6)]  # 30 s
    cues += [_cue(80 + 4 * k, 84 + 4 * k, "S03") for k in range(2)]  # 8 s
    (folder / "speakers.json").write_text(json.dumps(cards))
    (folder / "subs.en.json").write_text(json.dumps(cues))
    sf.write(str(folder / "audio.wav"), np.zeros(16_000 * 100, dtype=np.float32), 16_000)
    return folder


def test_prints_for_people_named_by_subtitles_or_season_voices(tmp_path: Path) -> None:
    folder = _final_episode(tmp_path)
    calls: list[int] = []

    def embed(audio: np.ndarray, rate: int) -> np.ndarray:
        calls.append(len(audio))
        return np.ones(8) / np.sqrt(8)

    bank_path = tmp_path / "Season 1.voices.json"
    assert voice_bank.refresh_episode(bank_path, folder, embed=embed) == 2
    prints = {p["name"]: p for p in VoiceBank.load(bank_path).prints}
    assert set(prints) == {"Richard Hatch", "Sean Kenniff"}  # not Dirk (8 s), nobody unnamed, no unsure LLM name
    assert prints["Sean Kenniff"]["speaker"] == "S02" and prints["Sean Kenniff"]["source"] == "subtitles"
    assert prints["Sean Kenniff"]["speech_s"] == 30.0 and len(prints["Sean Kenniff"]["embedding"]) == 8
    assert prints["Richard Hatch"]["embedding"] == [float(x) for x in _vec(1)]  # the card's own print is kept
    assert len(calls) == 8  # one embedding per long cue of Sean (6) and of Dirk (2: his 8 s go to the reference pool)
    pool = VoiceBank.load(bank_path).ref_pool
    assert [(p["name"], p["speaker"], p["speech_s"]) for p in pool] == [("Dirk Been", "S03", 8.0)]
    # speakers.json is not touched: the season voices stage compares it with what it would write
    import json
    assert json.loads((folder / "speakers.json").read_text())[1]["embedding"] is None


def test_refresh_twice_does_not_double_prints_nor_embed_again(tmp_path: Path) -> None:
    folder = _final_episode(tmp_path)
    calls: list[int] = []

    def embed(audio: np.ndarray, rate: int) -> np.ndarray:
        calls.append(1)
        return np.ones(8) / np.sqrt(8)

    bank_path = tmp_path / "Season 1.voices.json"
    bank = VoiceBank(bank_path)  # the first pass left prints with ids of the first numbering
    bank.add_episode(folder.name, [_speaker("S09", "Richard Hatch", _vec(1))],
                     [_cue(0, 30, "S09")])
    bank.add_episode("other", [_speaker("S01", "Rudy Boesch", _vec(7))], [])
    bank.save()
    voice_bank.refresh_episode(bank_path, folder, embed=embed)
    first = calls[:]
    voice_bank.refresh_episode(bank_path, folder, embed=embed)
    assert calls == first  # the earlier print of Sean (same id, name and cues) is reused
    prints = VoiceBank.load(bank_path).prints
    mine = [(p["speaker"], p["name"]) for p in prints if p["episode"] == folder.name]
    assert sorted(mine) == [("S01", "Richard Hatch"), ("S02", "Sean Kenniff")]  # no S09, no duplicates
    assert [p["name"] for p in prints if p["episode"] == "other"] == ["Rudy Boesch"]  # other episodes untouched


def test_add_episode_keeps_the_llm_confidence_rule_for_llm_only_names() -> None:
    bank = VoiceBank(Path("unused.json"))
    cues = [_cue(0, 40, "S01")]
    unsure = _speaker("S01", "Ann Lee", _vec(1), name_source="llm", llm_confidence=0.5)
    assert bank.add_episode("e", [unsure], cues) == 0
    assert bank.add_episode("e", [{**unsure, "llm_confidence": 0.9}], cues) == 1
    assert bank.add_episode("e", [{**unsure, "name_source": "subtitles"}], cues) == 1


# ---------------------------------------------------------------- voice identities
def test_person_key_and_same_key() -> None:
    assert voice_bank.is_identity("V01") and voice_bank.is_identity("V123")
    assert not voice_bank.is_identity("V1") and not voice_bank.is_identity("Val") and not voice_bank.is_identity(None)
    assert voice_bank.person_key({"name": " Val   Collins ", "identity": "V01"}) == "Val Collins"
    assert voice_bank.person_key({"name": None, "identity": "V03"}) == "V03"
    assert voice_bank.person_key({"name": None}) is None and voice_bank.person_key({"name": "", "identity": "x"}) is None
    assert voice_bank.same_key("V01", "V01") and not voice_bank.same_key("V01", "V02")
    assert voice_bank.same_key("Jon Misch", "John Misch") and not voice_bank.same_key("V01", "Val Collins")


def _unnamed(sid: str, emb: list[float], **extra: Any) -> dict[str, Any]:
    return _speaker(sid, None, emb, **extra)


def test_identities_are_issued_matched_and_skipped(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    ep1 = [_unnamed("S01", _vec(1)), _unnamed("S02", _vec(2)),
           _speaker("S03", "Val Collins", _vec(3)),  # named by the LLM: no identity
           _unnamed("S04", _vec(4), role="mixed voices"),  # a mix of voices
           _unnamed("S05", _vec(5), speech_s=3.0)]  # too little speech, even for the reference pool
    short = [_unnamed("S01", _vec(1)), _unnamed("S05", _vec(5), speech_s=10.0)]
    voice_bank.resolve_identities(short, VoiceBank(tmp_path / "other.voices.json"), "ep1", [], pool_short=False)
    assert [s.get("identity") for s in short] == ["V01", None]  # pool_short off: 10 s is too little, as before
    notes = voice_bank.resolve_identities(ep1, bank, "ep1", [])
    assert [s.get("identity") for s in ep1] == ["V01", "V02", None, None, None] and len(notes) == 2
    assert ep1[0]["identity_evidence"] == "a new voice of the season"
    assert bank.add_episode("ep1", ep1, []) == 3  # two identities and the named one
    assert [(p["name"], p["identity"], p["source"]) for p in bank.prints if p["identity"]] == [
        (None, "V01", "identity"), (None, "V02", "identity")]

    ep2 = [_unnamed("S01", _vec(11, 0.3, base=2)), _unnamed("S02", _vec(12))]  # V02's voice, a new voice
    voice_bank.resolve_identities(ep2, bank, "ep2", [])
    assert [s["identity"] for s in ep2] == ["V02", "V03"]
    assert ep2[0]["identity_evidence"].startswith("voice bank: ") and "S02 of ep1" in ep2[0]["identity_evidence"]
    bank.add_episode("ep2", ep2, [])

    # a rerun of ep2 starts clean, keeps its own ids and leaves the other episodes' ids alone
    ep2b = [_unnamed("S01", _vec(11, 0.3, base=2)), _unnamed("S02", _vec(12))]
    ep2b[0]["identity"] = "V09"  # stale
    voice_bank.resolve_identities(ep2b, bank, "ep2", [])
    assert [s["identity"] for s in ep2b] == ["V02", "V03"]
    assert {(p["episode"], p["identity"]) for p in bank.prints if p["identity"]} == {
        ("ep1", "V01"), ("ep1", "V02"), ("ep2", "V02"), ("ep2", "V03")}


def test_two_clusters_of_one_episode_never_share_an_identity(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_unnamed("S01", _vec(1), identity="V01")], [])
    ep2 = [_unnamed("S01", _vec(11, 0.2, base=1)), _unnamed("S02", _vec(12, 0.2, base=1), speech_s=90.0)]
    voice_bank.resolve_identities(ep2, bank, "ep2", [])
    assert {s["identity"] for s in ep2} == {"V01", "V02"}
    assert ep2[1]["identity"] == "V01"  # the cluster with more speech takes the match


def test_identity_prints_stay_out_of_names_and_rechecks(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_unnamed("S01", _vec(1), identity="V01"), _speaker("S02", "Val Collins", _vec(2))], [])
    assert [m["name"] for m in bank.match(_vec(1), "ep2")] == ["Val Collins"]
    assert [m["identity"] for m in bank.match_identities(_vec(1), "ep2")] == ["V01"]
    assert bank.match_identities(_vec(1), "ep1") == []  # only other episodes
    people = {voice_bank.person_key(p): p for p in bank.people()}
    assert people["V01"]["name"] is None and people["V01"]["identity"] == "V01"
    assert people["Val Collins"]["name"] == "Val Collins"
    for i, ep in enumerate(("ep2", "ep3", "ep4")):  # the voice of V01 under a name elsewhere must not rename it
        bank.add_episode(ep, [_speaker("S02", "Baylor Wilson", _vec(30 + i, 0.2, base=1))], [])
    assert voice_bank.recheck(bank) == []


# --- Wave 4B: unnamed recurring voices add up in the reference pool -------------------------------------------------

def _near(base: int, cos: float, seed: int = 99) -> list[float]:
    """A vector with exactly ``cos`` similarity to ``_vec(base)``."""
    u = np.asarray(_vec(base))
    u = u / np.linalg.norm(u)
    w = np.random.default_rng(seed).standard_normal(256)
    w = w - (w @ u) * u
    w = w / np.linalg.norm(w)
    return list(cos * u + float(np.sqrt(1 - cos * cos)) * w)


def _resolve_add(bank: VoiceBank, episode: str, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    voice_bank.resolve_identities(cards, bank, episode, [])
    bank.add_episode(episode, cards, [])
    return cards


def test_a_short_unnamed_voice_adds_up_over_episodes_in_the_pool(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    ep1 = _resolve_add(bank, "ep1", [_unnamed("S01", _vec(1), speech_s=7.0)])
    assert ep1[0]["identity"] == "V01" and ep1[0]["identity_evidence"] == "a new voice of the season"
    assert bank.reference_people() == []  # 7 s in one episode: no clip yet
    ep2 = _resolve_add(bank, "ep2", [_unnamed("S03", _vec(11, 0.2, base=1), speech_s=8.0)])
    assert ep2[0]["identity"] == "V01" and "S01 of ep1" in ep2[0]["identity_evidence"]
    pid = ep1[0]["person_id"]
    assert pid and ep2[0]["person_id"] == pid
    assert bank.prints == [] and [(p["episode"], p["identity"], p["person_id"]) for p in bank.ref_pool] == [
        ("ep1", "V01", pid), ("ep2", "V01", pid)]
    # recognition stays prints only
    assert bank.people() == [] and bank.match(_vec(1), "ep3") == [] and bank.match_identities(_vec(1), "ep3") == []
    assert voice_bank.recheck(bank) == []
    assert [(m["identity"], m["pool"]) for m in bank.match_identities(_vec(1), "ep3", include_pool=True)] == [
        ("V01", True)]
    people = bank.reference_people()
    assert [(p["identity"], p["name"], p["speech_s"], p["episodes"], p["person_id"]) for p in people] == [
        ("V01", None, 15.0, ["ep1", "ep2"], pid)]

    # a rerun of ep1 keeps V01 (its own earlier pool entry and ep2's), no new identity is issued
    again = _resolve_add(bank, "ep1", [_unnamed("S01", _vec(1), speech_s=7.0)])
    assert again[0]["identity"] == "V01" and again[0]["person_id"] == pid
    assert bank.data["next_identity"] == 2 and len(bank.ref_pool) == 2

    # 25 s in ep3: a print now, the same identity and the same person
    ep3 = _resolve_add(bank, "ep3", [_unnamed("S02", _vec(12, 0.2, base=1), speech_s=25.0)])
    assert ep3[0]["identity"] == "V01" and ep3[0]["person_id"] == pid
    assert "identity_pool" not in ep3[0]
    assert [(p["episode"], p["identity"], p["person_id"]) for p in bank.prints] == [("ep3", "V01", pid)]
    # Winning score's own provenance: print vector hits print (pool=False); pool vector hits ep1 pool (pool=True)
    assert [(m["identity"], m["pool"]) for m in bank.match_identities(_vec(12, 0.2, base=1), "ep4", include_pool=True)] == [
        ("V01", False)]
    assert [(m["identity"], m["pool"]) for m in bank.match_identities(_vec(1), "ep4", include_pool=True)] == [
        ("V01", True)]
    assert [p["speech_s"] for p in bank.reference_people()] == [40.0]
    assert bank.data["next_identity"] == 2


def test_a_rerun_of_the_only_episode_keeps_the_pool_identity(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    first = _resolve_add(bank, "ep1", [_unnamed("S01", _vec(1), speech_s=7.0)])
    again = _resolve_add(bank, "ep1", [_unnamed("S01", _vec(11, 0.2, base=1), speech_s=7.0)])
    assert again[0]["identity"] == "V01" and again[0]["person_id"] == first[0]["person_id"]
    assert bank.data["next_identity"] == 2 and len(bank.ref_pool) == 1
    grown = _resolve_add(bank, "ep1", [_unnamed("S01", _vec(1), speech_s=30.0)])  # crosses MIN_SPEECH_S on a rerun
    assert grown[0]["identity"] == "V01" and grown[0]["person_id"] == first[0]["person_id"]
    assert bank.ref_pool == [] and len(bank.prints) == 1
    off = [_unnamed("S01", _vec(1), speech_s=30.0)]  # pool_short off still finds the earlier run
    voice_bank.resolve_identities(off, bank, "ep1", [], pool_short=False)
    assert off[0]["identity"] == "V01"
    # Pool-tier rerun with opposite gender must not merge into the earlier female entry
    other_short = [{**_unnamed("S01", _vec(1), speech_s=8.0), "gender": "male"}]
    voice_bank.resolve_identities(other_short, bank, "ep1", [])
    assert other_short[0]["identity"] == "V02" and other_short[0].get("identity_pool") is True


def test_pool_matches_need_a_higher_score(tmp_path: Path) -> None:
    assert voice_bank.STRONG < 0.76 < voice_bank.POOL_IDENTITY_STRONG == 0.78
    printed = VoiceBank(tmp_path / "prints.voices.json")
    _resolve_add(printed, "ep1", [_unnamed("S01", _vec(1))])  # 60 s: a print
    long_card = [_unnamed("S01", _near(1, 0.76))]
    voice_bank.resolve_identities(long_card, printed, "ep2", [])
    assert long_card[0]["identity"] == "V01"  # print against print: STRONG is enough
    short_card = [_unnamed("S01", _near(1, 0.76), speech_s=8.0)]
    voice_bank.resolve_identities(short_card, printed, "ep2", [])
    assert short_card[0]["identity"] == "V02"  # a short cluster needs POOL_IDENTITY_STRONG, also against a print
    short_card = [_unnamed("S01", _near(1, 0.8), speech_s=8.0)]
    voice_bank.resolve_identities(short_card, printed, "ep2", [])
    assert short_card[0]["identity"] == "V01"

    pooled = VoiceBank(tmp_path / "pool.voices.json")
    _resolve_add(pooled, "ep1", [_unnamed("S01", _vec(1), speech_s=7.0)])
    for speech_s in (60.0, 8.0):
        card = [_unnamed("S01", _near(1, 0.76), speech_s=speech_s)]
        voice_bank.resolve_identities(card, pooled, "ep2", [])
        assert card[0]["identity"] != "V01"  # known from a pool entry only: 0.76 is not enough
        card = [_unnamed("S01", _near(1, 0.8), speech_s=speech_s)]
        voice_bank.resolve_identities(card, pooled, "ep2", [])
        assert card[0]["identity"] == "V01"
    card = [_unnamed("S01", _vec(1))]
    voice_bank.resolve_identities(card, pooled, "ep2", [], pool_short=False)
    assert card[0]["identity"] != "V01"  # pool_short off: pool entries are not read


def test_an_unclear_pool_match_merges_nobody(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_anon("S01", "V01", _vec(1), 7.0), _anon("S02", "V02", _near(1, 0.97), 7.0)], [])
    card = [{**_unnamed("S01", _near(1, 0.95, seed=7), speech_s=8.0), "gender": "male"}]
    voice_bank.resolve_identities(card, bank, "ep2", [])
    assert card[0]["identity"] == "V03" and card[0]["identity_evidence"] == "a new voice of the season"
    # A short probe cannot merge when a print (V04) and a pool entry (V01) are within MARGIN
    bank.add_episode("ep3", [_anon("S01", "V04", _vec(1), 60.0)], [])
    short_probe = [{**_unnamed("S01", _near(1, 0.95, seed=7), speech_s=8.0), "gender": "male"}]
    voice_bank.resolve_identities(short_probe, bank, "ep2", [])
    assert short_probe[0]["identity"] not in ("V01", "V02", "V04")
    # A long print-tier probe checks prints first, so short pool entries never break MARGIN for established prints
    long_probe = [{**_unnamed("S01", _near(1, 0.95, seed=7), speech_s=60.0), "gender": "male"}]
    voice_bank.resolve_identities(long_probe, bank, "ep2", [])
    assert long_probe[0]["identity"] == "V04"


def test_short_pool_duplicate_does_not_fragment_main_print_voice(tmp_path: Path) -> None:
    """Regression (Opus Must-Fix #1): a short cameo below 0.78 minted as V02 must not block V01 in ep3."""
    bank = VoiceBank(tmp_path / "s.voices.json")
    _resolve_add(bank, "ep1", [_unnamed("S01", _vec(1), speech_s=60.0)])  # V01 print
    ep2 = _resolve_add(bank, "ep2", [_unnamed("S01", _near(1, 0.76, seed=9), speech_s=8.0)])  # < 0.78 -> V02 pool
    assert ep2[0]["identity"] == "V02" and ep2[0].get("identity_pool") is True
    ep3 = _resolve_add(bank, "ep3", [_unnamed("S01", _near(1, 0.97, seed=11), speech_s=60.0)])
    assert ep3[0]["identity"] == "V01" and "identity_pool" not in ep3[0]


def test_weak_pool_entry_cannot_bypass_pool_threshold_via_weak_print(tmp_path: Path) -> None:
    """Regression (Sol & Neon Must-Fix #1): V01 with weak print + 0.76 pool stays rejected; 0.76 print still passes."""
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_anon("S01", "V01", _vec(2), 60.0)], [])  # unrelated print
    bank.add_episode("ep2", [_anon("S01", "V01", _near(1, 0.76, seed=3), 7.0)], [])  # pool at 0.76 to _vec(1)
    long_card = [{**_unnamed("S01", _vec(1), speech_s=60.0), "gender": "male"}]
    voice_bank.resolve_identities(long_card, bank, "ep3", [])
    assert long_card[0]["identity"] != "V01"

    # Inverse: valid print at 0.76 >= STRONG still matches even when pool is 0.77 < POOL_IDENTITY_STRONG
    bank2 = VoiceBank(tmp_path / "s2.voices.json")
    bank2.add_episode("ep1", [_anon("S01", "V01", _near(1, 0.76, seed=3), 60.0)], [])
    bank2.add_episode("ep2", [_anon("S01", "V01", _near(1, 0.77, seed=5), 7.0)], [])
    long_card2 = [{**_unnamed("S01", _vec(1), speech_s=60.0), "gender": "male"}]
    voice_bank.resolve_identities(long_card2, bank2, "ep3", [])
    assert long_card2[0]["identity"] == "V01"


def test_short_probe_rejects_opposite_gender_print_and_pool_stays_out_of_season_voices(tmp_path: Path) -> None:
    """Regression (Sol Should-Fix, Neon Must-Fix #2 & Should-Fix #3)."""
    from stt.season_voices import EpisodeData, Word, _season_card_key

    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_anon("S01", "V01", _vec(1), 60.0)], [])  # male print
    short_woman = [_unnamed("S01", _vec(1), speech_s=8.0)]  # female
    voice_bank.resolve_identities(short_woman, bank, "ep2", [])
    assert short_woman[0]["identity"] == "V02" and short_woman[0].get("identity_pool") is True
    assert _season_card_key(short_woman[0]) is None
    long_woman = [_unnamed("S02", _vec(3), speech_s=60.0)]
    voice_bank.resolve_identities(long_woman, bank, "ep2", [])
    assert _season_card_key(long_woman[0]) == long_woman[0]["identity"]
    ep = EpisodeData(
        folder=tmp_path,
        words=[Word(0.0, 1.0, "hi"), Word(1.0, 2.0, "ok")],
        raw_words=[{"speaker": "S01", "text": "hi"}, {"speaker": "S02", "text": "ok"}],
        cards=[short_woman[0], long_woman[0]],
        records=[],
        offset=0.0,
        emb=np.zeros((2, 8), dtype=np.float32),
        original=False,
        sources={},
    )
    assert ep.word_keys() == [None, long_woman[0]["identity"]]


def test_a_pool_entry_of_the_other_gender_never_matches(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_anon("S01", "V01", _vec(1), 7.0)], [])  # male
    assert bank.match_identities(_vec(1), "ep2", include_pool=True, gender="female") == []
    assert len(bank.match_identities(_vec(1), "ep2", include_pool=True, gender="male")) == 1
    assert len(bank.match_identities(_vec(1), "ep2", include_pool=True)) == 1
    for speech_s in (8.0, 60.0):
        woman = [_unnamed("S01", _vec(1), speech_s=speech_s)]  # ``_speaker``: female
        voice_bank.resolve_identities(woman, bank, "ep2", [])
        assert woman[0]["identity"] != "V01" and woman[0]["identity_evidence"] == "a new voice of the season"
        unknown = [{**_unnamed("S01", _vec(1), speech_s=speech_s), "gender": None}]
        voice_bank.resolve_identities(unknown, bank, "ep2", [])
        assert unknown[0]["identity"] == "V01"


def test_main_voices_are_numbered_before_short_ones(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    cards = [_unnamed("S01", _vec(1), speech_s=19.0), _unnamed("S02", _vec(2), speech_s=30.0),
             _unnamed("S03", _vec(3), speech_s=6.0), _unnamed("S04", _vec(4), speech_s=90.0),
             _unnamed("S05", _vec(5), speech_s=4.9)]
    voice_bank.resolve_identities(cards, bank, "ep1", [])
    assert [s.get("identity") for s in cards] == ["V03", "V02", "V04", "V01", None]
    assert bank.add_episode("ep1", cards, []) == 2
    assert [p["identity"] for p in bank.ref_pool] == ["V03", "V04"]


def test_without_merging_short_unnamed_voices_get_no_identity(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json", merge_identities=False)  # anime
    for episode in ("ep1", "ep2"):
        cards = _resolve_add(bank, episode, [_unnamed("S01", _vec(1), speech_s=7.0), _unnamed("S02", _vec(2))])
        assert "identity" not in cards[0] and "person_id" not in cards[0]
    assert bank.ref_pool == [] and [p["identity"] for p in bank.prints] == ["V01", "V02"]


def test_one_short_unnamed_episode_gives_no_clip(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "s.voices.json")
    _resolve_add(bank, "ep1", [_unnamed("S01", _vec(1), speech_s=7.0)])
    assert [p["identity"] for p in bank.ref_pool] == ["V01"] and bank.prints == []
    assert bank.reference_people() == [] and bank.people() == []


def test_bank_without_next_identity_issues_after_the_largest(tmp_path: Path) -> None:
    import json

    path = tmp_path / "s.voices.json"
    bank = VoiceBank(path)
    bank.add_episode("ep1", [_unnamed("S01", _vec(1), identity="V07")], [])
    bank.data.pop("next_identity", None)  # a file of before the field
    path.write_text(json.dumps(bank.data), encoding="utf-8")
    loaded = VoiceBank.load(path)
    assert loaded.new_identity() == "V08" and loaded.new_identity() == "V09"
    loaded.save()
    assert VoiceBank.load(path).data["next_identity"] == 10
    loaded.add_episode("ep1", [], [])  # the prints of V07 are gone: ids are still not issued again
    assert loaded.new_identity() == "V10"


def test_refresh_episode_keeps_an_identity_print(tmp_path: Path) -> None:
    import json

    folder = _final_episode(tmp_path)
    cards = json.loads((folder / "speakers.json").read_text())
    cards[3].update(identity="V05", season_voice=True, embedding=None, cues=4)  # S04: the unnamed cluster
    (folder / "speakers.json").write_text(json.dumps(cards))
    records = json.loads((folder / "subs.en.json").read_text()) + [_cue(100 + 6 * k, 105 + 6 * k, "S04") for k in range(4)]
    (folder / "subs.en.json").write_text(json.dumps(records))
    calls: list[int] = []

    def embed(audio: np.ndarray, rate: int) -> np.ndarray:
        calls.append(1)
        return np.ones(8) / np.sqrt(8)

    bank_path = tmp_path / "Season 1.voices.json"
    voice_bank.refresh_episode(bank_path, folder, embed=embed)
    first = calls[:]
    voice_bank.refresh_episode(bank_path, folder, embed=embed)
    assert calls == first  # the identity print (same id, key and cue count) is reused
    prints = [p for p in VoiceBank.load(bank_path).prints if p["episode"] == folder.name]
    assert sorted((p["speaker"], p["name"], p["identity"]) for p in prints) == [
        ("S01", "Richard Hatch", None), ("S02", "Sean Kenniff", None), ("S04", None, "V05")]


def test_clip_states_and_locate_person_know_identities(tmp_path: Path) -> None:
    import json

    bank = VoiceBank(tmp_path / "s.voices.json")
    bank.add_episode("ep1", [_unnamed("S01", _vec(1), identity="V01")], [_cue(0, 30, "S01")])
    bank.save()
    rows = voice_bank.clip_states(bank.path, tmp_path / "refs")
    assert [(r["name"], r["identity"], r["state"]) for r in rows] == [(None, "V01", "missing")]
    folder = tmp_path / "ep1"
    folder.mkdir()
    (folder / "speakers.json").write_text(json.dumps([{"id": "S07", "name": None, "identity": "V01"}, {"id": "S08"}]))
    assert voice_bank.locate_person(folder, "V01", "S01")[0] == {"S07"}


def test_a_card_marked_mixed_by_an_override_gets_no_identity(tmp_path: Path) -> None:
    from stt.speakers import apply_overrides

    cards = [_unnamed("S01", _vec(1)), _unnamed("S02", _vec(2))]
    apply_overrides(cards, {"S02": {"mixed": True}})
    voice_bank.resolve_identities(cards, VoiceBank(tmp_path / "s.voices.json"), "ep1", [])
    assert [c.get("identity") for c in cards] == ["V01", None]


def test_stitched_sample_takes_the_longest_pieces_in_time_order() -> None:
    records = [_cue(0, 2, "S01", "a"), _cue(5, 8, "S01", "b"), _cue(10, 11, "S01", "short"),  # 1 s: too short
               _cue(12, 14.5, "S01", "c"), _cue(20, 23, "S01", "ov", overlap=True), _cue(30, 33, "S01", "on", ocr=True),
               _cue(40, 41.6, "S02", "other"), _cue(50, 52, "S01", "d")]
    sample = voice_bank.stitched_sample("S01", records)
    assert sample is not None and sample["stitched"] and sample["cues"] == 2
    assert sample["pieces"] == [[5.0, 8.0], [12.0, 14.5]]  # 3 s + 2.5 s reach 5 s; the 2 s pieces are not needed
    assert (sample["start"], sample["end"], sample["text"]) == (5.0, 14.5, "b c")


def test_stitched_sample_skips_a_piece_past_the_maximum_and_needs_two() -> None:
    records = [_cue(0, 6, "S01"), _cue(10, 15, "S01"), _cue(20, 22, "S01")]
    sample = voice_bank.stitched_sample({"S01"}, records)
    assert sample is not None and sample["pieces"] == [[0.0, 6.0], [20.0, 22.0]]  # 5 s piece would pass 9 s: skipped
    assert voice_bank.stitched_sample("S01", [_cue(0, 6, "S01")]) is None  # one piece is a contiguous stretch
    assert voice_bank.stitched_sample("S01", [_cue(0, 2, "S01"), _cue(5, 7, "S01")]) is None  # 4 s < 5 s
    assert voice_bank.stitched_sample("S01", [_cue(0, 9.5, "S01"), _cue(20, 22, "S01")]) is None


def test_reason_text_mentions_a_failed_stitch() -> None:
    text = voice_bank.reason_text({"episodes": 2, "stretches": 3, "other_voices": 3, "stitched_failed": 1})
    assert "склейка коротких кусков тоже не прошла" in text
    assert "склейка" not in voice_bank.reason_text({"episodes": 2, "stretches": 3, "other_voices": 3})


def test_no_print_of_a_tribe_name_unless_a_person_named_it(tmp_path: Path) -> None:
    from stt.tribes import nonperson_names

    cast = {"cast": [{"name": "Coach Wade", "role": "Contestant; Kalo tribe"}]}
    card = {"id": "S18", "name": "Kalo", "name_source": "subtitles", "embedding": [1.0, 0.0], "speech_s": 30.0, "cues": 37}
    guest = {"id": "S04", "name": "Barry", "name_source": "subtitles", "embedding": [0.0, 1.0], "speech_s": 30.0, "cues": 5}
    bank = VoiceBank(tmp_path / "v.json")
    assert bank.add_episode("E04", [card, guest], []) == 2  # no guard: as before
    assert bank.add_episode("E04", [card, guest], [], nonpersons=nonperson_names(cast), cast=cast) == 1
    assert [p["name"] for p in bank.prints] == ["Barry"]
    assert bank.add_episode("E04", [card], [], nonpersons=nonperson_names(cast), cast=cast, keep={"S18"}) == 1


# ---------------------------------------------------------------- permanent person ids (M5B)
def _v1_bank(path: Path) -> bytes:
    """A bank as the code before the person table wrote it: prints only, no ``people``."""
    prints = [
        {"episode": "ep1", "speaker": "S01", "name": "Jeff", "identity": None, "label_ru": "Джефф", "gender": "male",
         "speech_s": 90.0, "embedding": _vec(1), "samples": [{"start": 1.0, "end": 8.0, "text": "a", "cues": 1}]},
        {"episode": "ep1", "speaker": "S02", "name": None, "identity": "V01", "label_ru": None, "gender": "female",
         "speech_s": 30.0, "embedding": _vec(2), "samples": []},
        {"episode": "ep2", "speaker": "S04", "name": "Jeff Probst", "identity": None, "label_ru": "Джефф Пробст",
         "gender": "male", "speech_s": 80.0, "embedding": _vec(1, 0.2, base=1), "samples": []},
        {"episode": "ep2", "speaker": "S05", "name": "Kilby", "identity": None, "label_ru": "Килби", "gender": "male",
         "speech_s": 40.0, "embedding": _vec(3), "samples": []},
    ]
    raw = json.dumps({"schema": voice_bank.SCHEMA, "prints": prints, "conflicts": [], "next_identity": 2},
                     ensure_ascii=False, indent=1) + "\n"
    path.write_text(raw, encoding="utf-8")
    return path.read_bytes()


def _legacy_people(prints: list[dict[str, Any]]) -> list[tuple[str, list[str], float]]:
    """``people`` as the code before the person table grouped prints (by name, else identity, fuzzy names)."""
    people: list[dict[str, Any]] = []
    for p in prints:
        key = voice_bank.person_key(p)
        person = next((x for x in people if voice_bank.same_key(voice_bank.person_key(x) or "", key or "")), None)
        if person is None:
            person = {"name": p.get("name"), "identity": None if p.get("name") else key, "episodes": [], "speech_s": 0.0}
            people.append(person)
        elif p.get("name") and len(p["name"]) > len(person["name"] or ""):
            person["name"] = p["name"]
        person["episodes"].append(p["episode"])
        person["speech_s"] += p["speech_s"]
    return [(voice_bank.person_key(x) or "", sorted(set(x["episodes"])), x["speech_s"])
            for x in sorted(people, key=lambda x: -x["speech_s"])]


def test_v1_bank_is_read_losslessly_with_ids_in_memory_and_no_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "S.voices.json"
    raw = _v1_bank(path)
    bank = VoiceBank.load(path)
    people = bank.people()
    assert [(voice_bank.person_key(p) or "", p["episodes"], p["speech_s"]) for p in people] == \
        _legacy_people(json.loads(raw)["prints"])
    assert {voice_bank.person_key(p): p["person_id"] for p in people} == {"Jeff Probst": "P001", "V01": "P002",
                                                                          "Kilby": "P003"}
    assert bank.registry["P001"]["aliases"] == ["Jeff"] and bank.registry["P002"]["identity"] == "V01"
    assert path.read_bytes() == raw  # reading, people(), lookups: the v1 file is untouched
    voice_bank.clip_states(path, tmp_path / "refs")
    assert path.read_bytes() == raw
    again = VoiceBank.load(path)  # deterministic: the same ids from the same file
    assert {p["person_id"] for p in again.people()} == {"P001", "P002", "P003"} and again.find_person("Jeff") == "P001"
    bank.save()  # only an explicit save writes the table
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema"] == voice_bank.SCHEMA and saved["people_version"] == voice_bank.PEOPLE_VERSION
    assert [p["person_id"] for p in saved["prints"]] == ["P001", "P002", "P001", "P003"]
    assert saved["next_person_id"] == 4 and saved["next_identity"] == 2


def test_anonymous_voice_named_later_keeps_its_id_clip_manual_clip_and_stand_in(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    bank.add_episode("ep1", [_speaker("S01", None, _vec(1), identity="V01")], [])
    pid = bank.prints[0]["person_id"]
    assert voice_bank.is_person_id(pid) and bank.registry[pid]["identity"] == "V01"
    refs = [{"name": None, "identity": "V01", "person_id": pid, "wav": "V01.wav"},
            {"name": "Other One", "identity": None, "wav": "Other_One.wav"}]
    manual = [{"name": None, "identity": "V01", "person_id": pid, "wav": "V01.manual.wav", "source": "manual"}]
    standins = {"V01": {"voice": "teratts:ru_f2", "gender": "female", "person_id": pid}}
    # a rerun of the episode names the voice: the card's earlier print passes its id on
    named = _speaker("S01", "Danny Kilby", _vec(1))
    bank.add_episode("ep1", [named], [])
    assert named["person_id"] == pid and bank.prints[0]["person_id"] == pid
    assert bank.registry[pid]["display_name"] == "Danny Kilby" and bank.registry[pid]["identity"] == "V01"
    assert bank.data["next_person_id"] == int(pid[1:]) + 1  # no new id
    for card in (named, {"name": "Danny Kilby"}, {"identity": "V01"}, pid):
        assert voice_bank.find_entry(refs, card, bank) is refs[0]
        assert voice_bank.find_standin(standins, card, bank) == "V01"
        assert voice_bank.has_manual(manual, "Danny Kilby", None, bank)
    later = _speaker("S07", "Danny Kilby", _vec(1, 0.1, base=1))  # another episode, by name
    bank.add_episode("ep2", [later], [])
    assert later["person_id"] == pid and [p["person_id"] for p in bank.people()] == [pid]


def test_rename_and_cast_alias_keep_the_person_id(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    kilby = _speaker("S01", "Kilby", _vec(1))
    bank.add_episode("ep1", [kilby], [])
    pid, next_id = kilby["person_id"], bank.data["next_person_id"]
    assert bank.register_person("Danny Kilby", aliases=["Kilby", "Danny"]) == pid  # the cast's spellings
    assert bank.data["next_person_id"] == next_id and bank.registry[pid]["display_name"] == "Kilby"
    assert bank.rename_person("Kilby", "Daniel Kilby") == pid
    assert bank.prints[0]["name"] == "Daniel Kilby" and bank.find_person("Kilby") == pid
    assert bank.find_person("Danny Kilby") == pid and bank.data["next_person_id"] == next_id
    card = _speaker("S03", "Danny Kilby", _vec(1, 0.1, base=1))
    bank.add_episode("ep2", [card], [])
    assert card["person_id"] == pid and bank.registry[pid]["display_name"] == "Daniel Kilby"  # a manual name stays


def test_two_people_of_one_name_and_twins_stay_apart(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    first = bank.register_person("Alex Smith", gender="male")
    second = bank.register_person("Alex Smith", gender="female", distinct=True)
    assert first != second and bank.register_person("Alex Smith", person_id=second) == second
    refs = [{"name": "Alex Smith", "person_id": first, "wav": "a1.wav"},
            {"name": "Alex Smith", "person_id": second, "wav": "a2.wav"}]
    assert voice_bank.find_entry(refs, {"name": "Alex Smith", "person_id": second}, bank) is refs[1]
    assert voice_bank.find_entry(refs, second, bank) is refs[1]
    card = _speaker("S02", "Alex Smith", _vec(2), person_id=second)
    bank.add_episode("ep1", [_speaker("S01", "Alex Smith", _vec(1), person_id=first), card], [])
    assert card["person_id"] == second and {p["person_id"] for p in bank.people()} == {first, second}
    standins = {"Alex Smith": {"voice": "v1", "person_id": first}}
    assert voice_bank.find_standin(standins, card, bank) is None  # never the other Alex's voice
    twins = [bank.register_person("Nadiya Anderson"), bank.register_person("Natalie Anderson")]
    assert twins[0] != twins[1]


def test_merge_identities_off_never_merges_by_voice_or_spelling(tmp_path: Path) -> None:
    path = tmp_path / "S.voices.json"
    bank = VoiceBank(path, merge_identities=False)
    bank.add_episode("ep1", [_speaker("S01", "Jon Misch", _vec(1)), _speaker("S02", None, _vec(2), identity="V01")], [])
    bank.save()
    bank = VoiceBank.load(path, merge_identities=False)
    assert bank.find_person("John Misch") is None and bank.register_person("John Misch") != bank.find_person("Jon Misch")
    ep2 = [_speaker("S01", None, _vec(11, 0.2, base=1)), _speaker("S02", None, _vec(12, 0.2, base=2), cues=5)]
    attach_matches(ep2, bank, "ep2")
    assert ep2[0]["voice_bank"][0]["name"] == "Jon Misch"  # the evidence is still shown ...
    resolve(ep2, merge=False)
    assert ep2[0]["name"] is None  # ... but nobody is named by voice
    voice_bank.resolve_identities(ep2, bank, "ep2", [])
    assert ep2[1]["identity"] != "V01"  # the same sound is not the other episode's character
    assert voice_bank.recheck(bank) == []
    merged = VoiceBank(tmp_path / "T.voices.json")  # the default keeps today's behaviour
    merged.add_episode("ep1", [_speaker("S01", "Jon Misch", _vec(1))], [])
    assert merged.find_person("John Misch") == merged.prints[0]["person_id"]


def test_manual_metadata_survives_migration_and_reruns_are_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "S.voices.json"
    _v1_bank(path)
    refs = tmp_path / "S.references"
    refs.mkdir()
    manual = [{"name": "Jeff", "label_ru": "Джефф", "gender": "male", "wav": "Jeff.manual.wav", "text": "hi",
               "source": "manual", "episode": "ep1", "ranges": [[1.0, 4.0]], "duration": 3.0, "note": "by hand",
               "replaced": {"name": "Jeff Probst", "wav": "Jeff_Probst.wav"}}]
    (refs / "manual.json").write_text(json.dumps(manual, ensure_ascii=False), encoding="utf-8")
    bank = VoiceBank.load(path)
    auto = [{"name": "Jeff Probst", "person_id": bank.find_person("Jeff"), "wav": "Jeff_Probst.wav"},
            {"name": "Kilby", "person_id": bank.find_person("Kilby"), "wav": "Kilby.wav"}]
    index = voice_bank.write_index(refs, auto)
    assert [r["wav"] for r in index] == ["Jeff.manual.wav", "Kilby.wav"]  # the manual clip wins for its person
    assert index[0] == {k: v for k, v in manual[0].items() if k != "replaced"}  # every field kept
    assert json.loads((refs / "manual.json").read_text(encoding="utf-8")) == manual  # never rewritten
    stamp = (refs / "references.json").stat().st_mtime_ns
    assert voice_bank.write_index(refs, auto) == index and (refs / "references.json").stat().st_mtime_ns == stamp
    cards = [_speaker("S01", "Jeff Probst", _vec(1)), _speaker("S02", None, _vec(2), identity="V01")]
    bank.add_episode("ep1", cards, [])
    bank.save()
    snapshot = path.read_bytes()
    again = VoiceBank.load(path)
    again.add_episode("ep1", [dict(c) for c in cards], [])
    again.save()
    assert path.read_bytes() == snapshot  # the same episode again: the same ids, the same file


def test_separate_banks_do_not_collide(tmp_path: Path) -> None:
    show_a, show_b = VoiceBank(tmp_path / "A" / "S.voices.json"), VoiceBank(tmp_path / "B" / "S.voices.json")
    show_a.add_episode("S01E01", [_speaker("S01", "Amy Adams", _vec(1))], [])
    show_b.add_episode("S01E01", [_speaker("S01", "Bob Brown", _vec(2))], [])
    show_a.save()
    show_b.save()
    a, b = VoiceBank.load(show_a.path), VoiceBank.load(show_b.path)
    assert a.prints[0]["person_id"] == b.prints[0]["person_id"] == "P001"  # ids are per bank ...
    assert a.person("P001")["display_name"] == "Amy Adams" and b.person("P001")["display_name"] == "Bob Brown"
    assert a.find_person("Bob Brown") is None and b.find_person("Amy Adams") is None  # ... and never shared


def test_legacy_name_only_lookups_still_work(tmp_path: Path) -> None:
    refs = [{"name": "Jeff Probst", "identity": None, "wav": "Jeff.wav"}, {"name": None, "identity": "V02", "wav": "V.wav"}]
    assert voice_bank.find_entry(refs, {"name": "Jeff"}) is refs[0]  # no bank, no ids: spellings as before
    assert voice_bank.find_entry(refs, {"name": None, "identity": "V02"}) is refs[1]
    assert voice_bank.find_entry(refs, "V03") is None and voice_bank.has_manual(refs, "Jeff")
    assert voice_bank.find_standin({"Jeff Probst": {"voice": "x"}}, {"name": "Jeff"}) == "Jeff Probst"
    path = tmp_path / "S.voices.json"
    _v1_bank(path)
    bank = VoiceBank.load(path)
    assert voice_bank.find_entry(refs, {"name": "Jeff"}, bank) is refs[0]
    assert voice_bank.is_person_id("P012") and not voice_bank.is_person_id("V01") and not voice_bank.is_person_id(None)


def test_a_short_alias_does_not_pull_in_a_stranger(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    bank.add_episode("ep1", [_speaker("S01", "Jeff", _vec(1))], [])
    bank.add_episode("ep2", [_speaker("S01", "Jeff Probst", _vec(1, 0.1, base=1))], [])
    host = bank.find_person("Jeff")
    assert bank.registry[host]["display_name"] == "Jeff Probst" and bank.registry[host]["aliases"] == ["Jeff"]
    stranger = _speaker("S02", "Jeff Varner", _vec(5))
    bank.add_episode("ep3", [stranger], [])
    assert stranger["person_id"] != host  # "Jeff Varner" is not "Jeff Probst", whatever the alias "Jeff" says


def test_an_alias_is_not_a_fuzzy_key_for_clips_and_stand_ins(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    bank.add_episode("ep1", [_speaker("S01", "Jeff", _vec(1))], [])
    bank.add_episode("ep2", [_speaker("S01", "Jeff Probst", _vec(1, 0.1, base=1))], [])
    refs = [{"name": "Jeff Varner", "wav": "Varner.wav"}, {"name": "Jeff", "wav": "Probst.wav"}]
    assert voice_bank.find_entry(refs, {"name": "Jeff Probst"}, bank) is refs[1]  # the alias, exactly
    assert voice_bank.find_standin({"Jeff Varner": {"voice": "x"}}, {"name": "Jeff Probst"}, bank) is None


def test_a_cast_alias_on_a_card_finds_the_person_of_the_other_spelling(tmp_path: Path) -> None:
    cast = {"cast": [{"name": "Kilby", "aliases": ["Danny Kilby", "Danny"]}]}
    bank = VoiceBank(tmp_path / "S.voices.json")
    first = _speaker("S01", "Danny Kilby", _vec(1))
    bank.add_episode("ep1", [first], [], cast=cast)
    later = _speaker("S04", "Kilby", _vec(1, 0.1, base=1))  # same_person cannot tell: only the cast can
    bank.add_episode("ep2", [later], [], cast=cast)
    assert later["person_id"] == first["person_id"] and bank.data["next_person_id"] == 2


# --- M6B: reference pool of briefly heard people -------------------------------------------------------------------

def _short(sid: str, name: str, emb: list[float], speech_s: float = 7.0) -> dict[str, Any]:
    return {"id": sid, "name": name, "name_source": "subtitles", "gender": "female", "speech_s": speech_s,
            "embedding": emb, "cues": 4}


def test_short_speakers_go_to_the_reference_pool_not_to_prints(tmp_path: Path) -> None:
    path = tmp_path / "S.voices.json"
    bank = VoiceBank(path)
    emb = _vec(3)
    for episode in ("E01", "E02"):
        cards = [_short("S01", "Kim Spradlin", emb), _short("S02", "Tiny Voice", _vec(9), speech_s=3.0)]
        assert bank.add_episode(episode, cards, []) == 0
        assert cards[0]["person_id"] and "person_id" not in cards[1]
    assert bank.prints == [] and len(bank.ref_pool) == 2
    assert len({p["person_id"] for p in bank.ref_pool}) == 1
    assert bank.match(emb, "E03") == [] and bank.match_identities(emb, "E03") == []
    assert voice_bank.recheck(bank) == [] and bank.people() == []
    people = bank.reference_people()
    assert [(p["name"], p["episodes"], p["speech_s"]) for p in people] == [("Kim Spradlin", ["E01", "E02"], 14.0)]
    bank.add_episode("E01", [_short("S01", "Kim Spradlin", emb)], [])  # a rerun replaces, never doubles
    assert len(bank.ref_pool) == 2
    bank.save()
    again = VoiceBank.load(path)
    assert again.ref_pool == bank.ref_pool and again.reference_people()[0]["person_id"] == people[0]["person_id"]


def test_one_episode_of_short_speech_is_not_enough_for_a_clip(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    bank.add_episode("E01", [_short("S01", "Kim Spradlin", _vec(3))], [])
    assert bank.ref_pool and bank.reference_people() == []  # 7 s < MIN_POOL_TOTAL_S
    bank.add_episode("E02", [_speaker("S01", "Kim Spradlin", _vec(3))], [])  # a print elsewhere: always a person
    assert [p["speech_s"] for p in bank.reference_people()] == [67.0]
    assert [p["speech_s"] for p in bank.people()] == [60.0]  # people() stays prints only


def test_v1_bank_without_a_pool_is_not_rewritten(tmp_path: Path) -> None:
    path = tmp_path / "S.voices.json"
    raw = json.dumps({"schema": voice_bank.SCHEMA, "prints": [], "conflicts": []}).encode()
    path.write_bytes(raw)
    bank = VoiceBank.load(path)
    assert bank.ref_pool == [] and bank.reference_people() == []
    assert path.read_bytes() == raw


def test_pool_keeps_two_characters_of_one_voice_actor_apart(tmp_path: Path) -> None:
    """Anime (merge_identities off): two characters with one voice never share a pool person."""
    bank = VoiceBank(tmp_path / "S.voices.json", merge_identities=False)
    voice = _vec(5)
    for episode in ("E01", "E02"):
        bank.add_episode(episode, [_short("S01", "Naruto Uzumaki", voice), _short("S02", "Boruto Uzumaki", voice)], [])
    pids = {p["name"]: p["person_id"] for p in bank.ref_pool}
    assert len(set(pids.values())) == 2
    people = {p["name"]: p for p in bank.reference_people()}
    assert set(people) == {"Naruto Uzumaki", "Boruto Uzumaki"}
    assert all(p["speech_s"] == 14.0 for p in people.values())
    assert {p["person_id"] for p in bank.person_entries(pids["Naruto Uzumaki"], "Naruto Uzumaki")} == \
        {pids["Naruto Uzumaki"]}


# --- M6B review fixes: the reference pool's life cycle -------------------------------------------------------------

def _anon(sid: str, identity: str, emb: list[float], speech_s: float) -> dict[str, Any]:
    return {"id": sid, "name": None, "identity": identity, "gender": "male", "speech_s": speech_s,
            "embedding": emb, "cues": 4}


def test_crossing_the_print_threshold_keeps_the_person_id(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    emb = _vec(4)
    card = _short("S01", "Kim Spradlin", emb)
    bank.add_episode("E01", [card], [])  # 7 s: pool
    pid = card["person_id"]
    grown = _short("S01", "Kim Spradlin", emb, speech_s=30.0)
    bank.add_episode("E01", [grown], [])  # rerun, 30 s: a print now
    assert grown["person_id"] == pid and bank.prints[0]["person_id"] == pid and bank.ref_pool == []
    shrunk = _short("S01", "Kim Spradlin", emb)
    bank.add_episode("E01", [shrunk], [])  # and back to the pool
    assert shrunk["person_id"] == pid and bank.ref_pool[0]["person_id"] == pid and bank.prints == []


def test_an_anonymous_pool_voice_named_on_a_rerun_keeps_its_id(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    emb = _vec(6)
    anon = _anon("S01", "V01", emb, 7.0)
    bank.add_episode("E01", [anon], [])
    pid = anon["person_id"]
    named = _short("S01", "Parvati Shallow", emb, speech_s=30.0)  # V01 -> a name, and long enough for a print
    bank.add_episode("E01", [named], [])
    assert named["person_id"] == pid and bank.registry[pid]["display_name"] == "Parvati Shallow"


def test_a_stale_pool_entry_is_marked(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    bank.add_episode("E01", [{**_short("S01", "Kim Spradlin", _vec(3)), "embedding_stale": True}], [])
    assert bank.ref_pool[0]["stale"] is True
    bank.add_episode("E01", [_short("S01", "Kim Spradlin", _vec(3))], [])
    assert "stale" not in bank.ref_pool[0]


def test_rename_reaches_pool_entries(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    for episode in ("E01", "E02"):
        bank.add_episode(episode, [_short("S01", "Kim Spradln", _vec(3))], [])
    pid = bank.rename_person("Kim Spradln", "Kim Spradlin")
    assert {p["name"] for p in bank.ref_pool} == {"Kim Spradlin"}
    assert [p["name"] for p in bank.reference_people()] == ["Kim Spradlin"] and bank.find_person("Kim Spradlin") == pid


def test_a_v1_table_is_rebuilt_with_pool_only_people(tmp_path: Path) -> None:
    path = tmp_path / "S.voices.json"
    pool = [{"episode": ep, "speaker": "S01", "name": "Kim Spradlin", "identity": None, "gender": "female",
             "speech_s": 7.0, "embedding": _vec(3)} for ep in ("E01", "E02")]
    pool.append({"episode": "E01", "speaker": "S02", "name": None, "identity": "V04", "gender": "male",
                 "speech_s": 7.0, "embedding": _vec(8)})
    path.write_text(json.dumps({"schema": voice_bank.SCHEMA, "prints": [], "conflicts": [], "ref_pool": pool}),
                    encoding="utf-8")
    bank = VoiceBank.load(path)
    assert bank.find_person("Kim Spradlin") is not None and bank.find_person("V04") is not None
    assert [p["name"] for p in bank.reference_people()] == ["Kim Spradlin"]
    assert bank.new_identity() == "V05"  # pool identities are taken too


def test_person_entries_respect_merge_identities_off(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json", merge_identities=False)
    bank.ref_pool.append({"episode": "E01", "speaker": "S01", "name": "Jon Misch", "embedding": _vec(1)})
    assert bank.person_entries(None, "John Misch") == []
    merged = VoiceBank(tmp_path / "M.voices.json")
    merged.ref_pool.append({"episode": "E01", "speaker": "S01", "name": "Jon Misch", "embedding": _vec(1)})
    assert len(merged.person_entries(None, "John Misch")) == 1


def test_refresh_reuses_an_earlier_print_by_exact_name_only_when_merge_is_off(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    episode = tmp_path / "E01"
    episode.mkdir()
    (episode / "subs.en.json").write_text(json.dumps([_cue(0, 8, "S01")]), encoding="utf-8")
    card = {"id": "S01", "name": "John Misch", "name_source": "subtitles", "gender": "male", "speech_s": 8.0,
            "cues": 4}  # no embedding yet
    (episode / "speakers.json").write_text(json.dumps([card]), encoding="utf-8")
    old = {"episode": "E01", "speaker": "S01", "name": "Jon Misch", "embedding": _vec(1), "cues": 4,
           "embedding_model": "fake", "speech_s": 8.0}
    fresh: list[str] = []
    monkeypatch.setattr(voice_bank, "embedding_model_name", lambda embed=None: "fake")
    monkeypatch.setattr(voice_bank, "person_embedding", lambda *args, **kwargs: (fresh.append("x"), _vec(9))[1])
    for merge, expected in ((True, []), (False, ["x"])):
        fresh.clear()
        path = tmp_path / f"refresh-{merge}.voices.json"
        VoiceBank(path, {"schema": voice_bank.SCHEMA, "prints": [], "conflicts": [], "ref_pool": [dict(old)]}).save()
        voice_bank.refresh_episode(path, episode, "cpu", lambda audio, rate: np.zeros(2), merge_identities=merge)
        assert fresh == expected  # "Jon" / "John" is one person only with merges on


def test_clip_states_show_pool_only_people_with_their_clip_marks(tmp_path: Path) -> None:
    bank = VoiceBank(tmp_path / "S.voices.json")
    for episode in ("E01", "E02"):
        bank.add_episode(episode, [_short("S01", "Kim Spradlin", _vec(3)), _short("S02", "Tai Trang", _vec(7))], [])
    bank.save()
    refs = tmp_path / "S.references"
    refs.mkdir()
    pid = bank.find_person("Kim Spradlin")
    entry = {"name": "Kim Spradlin", "person_id": pid, "gender": "female", "wav": "Kim_Spradlin.wav", "text": "hi",
             "episode": "E01", "start": 1.0, "end": 6.0, "score": 0.8, "music_db": -30.0, "cross_episode": True,
             "degraded": "band_limited_radio", "acoustic_flags": ["band_limited_radio"]}
    (refs / "references.json").write_text(json.dumps([entry]), encoding="utf-8")
    rows = {r["name"]: r for r in voice_bank.clip_states(bank.path, refs)}
    assert set(rows) == {"Kim Spradlin", "Tai Trang"}
    kim, tai = rows["Kim Spradlin"], rows["Tai Trang"]
    assert kim["state"] == "auto" and kim["speech_s"] == 14.0 and kim["person_id"] == pid
    assert kim["cross_episode"] is True and kim["degraded"] == "band_limited_radio"
    assert kim["acoustic_flags"] == ["band_limited_radio"]
    assert tai["state"] == "missing" and tai["speech_s"] == 14.0 and "degraded" not in tai


def test_other_voice_seconds_reads_the_active_diarization(tmp_path: Path) -> None:
    """Not the alphabetically first ``diarization.*.json``: the one ``voice.*.json`` names (a regrouped refinement)."""
    import json

    folder = tmp_path / "ep"
    folder.mkdir()
    (folder / "speakers.json").write_text(json.dumps([{"id": "S01", "diarizer_label": "SPEAKER_00"},
                                                      {"id": "S02", "diarizer_label": "SPEAKER_01"}]))
    # the raw file (sorted first) has other labels and another speaker in 0-9 s
    (folder / "diarization.a.json").write_text(json.dumps({"turns": [
        {"speaker": "7", "start": 0.0, "end": 9.0}, {"speaker": "8", "start": 0.0, "end": 9.0}]}))
    (folder / "diarization.a.refined.r.json").write_text(json.dumps({"turns": [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 9.0}, {"speaker": "SPEAKER_01", "start": 6.0, "end": 9.0}]}))
    (folder / "voice.a.json").write_text(json.dumps({"diarization": "diarization.a.refined.r.json"}))
    assert voice_bank.other_voice_seconds(folder, "S01", 0.0, 9.0) == 3.0
    assert voice_bank.other_voice_seconds(folder, {"S01", "S02"}, 0.0, 9.0) == 0.0


def test_voice_bank_does_not_merge_distinct_cast_members(tmp_path: Path) -> None:
    cast = {"cast": [
        {"name": "Sophie Segreti", "gender": "female", "role": "Contestant"},  # no aliases!
        {"name": "Sophi Balerdi", "gender": "female", "role": "Contestant"},
        {"name": "Jeff Probst", "aliases": ["Jeff"], "gender": "male", "role": "Host"},
        {"name": "Jeff Varner", "aliases": ["Jeff"], "gender": "male", "role": "Contestant"},
    ]}
    bank = VoiceBank(tmp_path / "S49.voices.json")
    p1 = bank.register_person("Sophie Segreti", gender="female", cast=cast)
    p2 = bank.register_person("Sophi", gender="female", cast=cast)
    assert p1 != p2
    assert bank.find_person("Sophi", cast=cast) == p2
    assert bank.find_person("Sophie", cast=cast) == p1
    # Shared exact alias ("Jeff") must not collapse two distinct cast members.
    j1 = bank.register_person("Jeff Probst", gender="male", aliases=["Jeff"], cast=cast)
    j2 = bank.register_person("Jeff Varner", gender="male", aliases=["Jeff"], cast=cast)
    assert j1 != j2
    assert bank.find_person("Jeff Probst", aliases=["Jeff"], cast=cast) == j1
    assert bank.find_person("Jeff Varner", aliases=["Jeff"], cast=cast) == j2
