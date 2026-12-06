from __future__ import annotations

from typing import Any

from utils.text_normalizer import unstress_function_words, accent_cue, fill_dictionary_stress, ruaccent_pass


class _Accentizer:
    """Marks the first vowel of every word it is given and records what it got."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def process_all(self, text: str, skip_regex: Any = None) -> str:
        self.calls.append((text, skip_regex))
        import re

        vowel = "аеиоуыэюяАЕИОУЫЭЮЯ"
        return re.sub(rf"\b([^\W\d_{vowel}]*)([{vowel}])", r"\1+\2", text) if not skip_regex else text


def test_accent_cue_reads_the_pieces_between_ellipses_alone() -> None:
    fake = _Accentizer()
    assert accent_cue(fake, "Это... страшно!") == "+Это... стр+ашно!"
    assert [c[0] for c in fake.calls] == ["Это", " страшно!"]
    fake.calls.clear()
    assert accent_cue(fake, "…Так") == "…Т+ак"
    assert [c[0] for c in fake.calls] == ["Так"]


def test_ruaccent_pass_per_cue_sends_each_cue_alone() -> None:
    fake = _Accentizer()
    rows = [{"index": 1, "_normalized_text": "Это мы."}, {"index": 2, "_normalized_text": "Вот она."}]
    out = ruaccent_pass(rows, fake, batch_size=10, per_cue=True)  # type: ignore[arg-type]
    assert [r["text"] for r in out] == [["+Это м+ы."], ["В+от +она."]]
    assert fake.calls == [("Это мы.", None), ("Вот она.", None)]  # no joined list string
    fake.calls.clear()
    ruaccent_pass(rows, fake, batch_size=10)  # type: ignore[arg-type]
    assert len(fake.calls) == 1 and fake.calls[0][0].startswith("['")  # the default stays the joined batch


def test_fill_dictionary_stress() -> None:
    accents = {"это": "+это", "сразу": "ср+азу", "было": "б+ыло", "льюис": "ль+юис", "замок": "з+амок"}
    omographs = {"замок": ["з+амок", "зам+ок"]}
    assert fill_dictionary_stress("Это мы сразу, Льюис.", accents, omographs) == "+Это мы ср+азу, Ль+юис."
    assert fill_dictionary_stress("н+е было сез+она", accents, omographs) == "н+е было сез+она"  # stress moved
    assert fill_dictionary_stress("в+от замок", accents, omographs) == "в+от замок"  # a homograph
    assert fill_dictionary_stress("ср+азу всё", accents, omographs) == "ср+азу всё"  # marked / ё
    assert fill_dictionary_stress("Род-Айленд", accents, omographs) == "Род-Айленд"  # not in the dictionary


def test_fill_dictionary_stress_leaves_a_hyphen_particle_alone() -> None:
    accents = {"таки": "так+и", "нибудь": "ниб+удь", "общаются": "общ+аются", "обо": "об+о", "кое": "к+ое",
               "помнит": "п+омнит"}
    assert fill_dictionary_stress("он+и вс+ё-таки общаются", accents, {}) == "он+и вс+ё-таки общ+аются"
    assert fill_dictionary_stress("кто-нибудь", {"кто": "кт+о", **accents}, {}) == "кто-нибудь"
    assert fill_dictionary_stress("таки пришёл", accents, {}) == "так+и пришёл"  # alone it is a word
    # two-vowel unstressed preposition ("обо") and hyphen prefix ("кое-") stay unstressed after unstress_function_words
    assert fill_dictionary_stress(unstress_function_words("он п+омнит об+о мн+е"), accents, {}) == "он п+омнит обо мн+е"
    assert fill_dictionary_stress(unstress_function_words("К+ое-чт+о и к+ое-кто"), accents, {}) == "Кое-чт+о и кое-кто"
    assert fill_dictionary_stress(unstress_function_words("он помнит к+ое-чт+о"), accents, {}) == "он п+омнит кое-чт+о"


def test_user_stress_marks_win_and_leave_the_display() -> None:
    from utils.text_normalizer import keep_user_stress, strip_user_stress

    assert strip_user_stress("Это зам+ок, а не 2+2. +Эрик!") == "Это замок, а не 2+2. Эрик!"
    assert keep_user_stress("+Это з+амок на двер+и.", "Это зам+ок на двери.") == "+Это зам+ок на двер+и."
    assert keep_user_stress("Т+ы из +Айовы, д+а?", "Ты из Ай+овы, да?") == "Т+ы из Ай+овы, д+а?"
    # number expansion adds words: the marked one is still found in order
    assert keep_user_stress("В дв+е т+ысячи гор+оде зам+ок", "В 2000 город+е з+амок") == "В дв+е т+ысячи город+е з+амок"
    assert keep_user_stress("+Это всё", "Это всё") == "+Это всё"


def test_unstress_function_words() -> None:
    assert unstress_function_words("Он+и б+ыли н+а моём плот+у.") == "Он+и б+ыли на моём плот+у."
    assert unstress_function_words("Н+е хоч+у д+о конц+а, н+о б+ез неё.") == "Не хоч+у до конц+а, но без неё."
    assert unstress_function_words("н+е было, н+а берег, н+и за что, н+е за что") == "н+е было, н+а берег, н+и за что, н+е за что"
    assert unstress_function_words("Д+а, з+амок на д+ому") == "Д+а, з+амок на д+ому"  # other words stay
    assert unstress_function_words("Н+а") == "На"  # nothing after it


def test_unstress_hyphen_particles() -> None:
    assert unstress_function_words("Кт+о-ниб+удь и ког+о-либ+о.") == "Кт+о-нибудь и ког+о-либо."
    assert unstress_function_words("Кт+о-т+о, скаж+и-к+а, так-т+аки.") == "Кт+о-то, скаж+и-ка, так-таки."
    assert unstress_function_words("К+ое-чт+о и к+ой-как.") == "Кое-чт+о и кой-как."
    assert unstress_function_words("Т+о есть, к+а и ниб+удь") == "Т+о есть, к+а и ниб+удь"  # no hyphen: untouched


def test_case_aware_ruaccent_resolves_capitalized_homographs_and_keeps_case() -> None:
    from utils.text_normalizer import CaseAwareRUAccent, _apply_stress_case

    assert _apply_stress_case("Готов", "гот+ов") == "Гот+ов"
    assert _apply_stress_case("ГОТОВ", "гот+ов") == "ГОТ+ОВ"
    assert _apply_stress_case("Острова", "+острова") == "+Острова"
    assert _apply_stress_case("Все", "вс+ё") == "Вс+ё"
    assert _apply_stress_case("Елка", "+ёлка") == "+Ёлка"
    assert _apply_stress_case("ЕЛКА", "+ёлка") == "+ЁЛКА"
    assert _apply_stress_case("готов", "гот+ов") == "гот+ов"

    seen: list[tuple[list[str], list[str], list[int]]] = []

    class _FakeOmographModel:
        def classify(self, texts: list[str], hypotheses: list[str], counts: list[int]) -> list[str]:
            seen.append((list(texts), list(hypotheses), list(counts)))
            out: list[str] = []
            offset = 0
            for n in counts:
                out.append(hypotheses[offset + n - 1])  # pick the second variant (e.g. гот+ов / пот+ом)
                offset += n
            return out

    acc = CaseAwareRUAccent()
    acc.omographs = {
        "готов": ["г+отов", "гот+ов"],
        "потом": ["п+отом", "пот+ом"],
        "замок": ["з+амок", "зам+ок"],
    }
    acc.custom_dict = {"замок": "з+амок"}
    acc.omograph_model = _FakeOmographModel()

    tokens = ["Готов", "?", "Замок", "Потом", "ГОТОВ"]
    snapshot = list(tokens)
    out = acc._process_omographs(tokens)
    assert tokens == snapshot  # caller's list is not mutated
    assert out == ["Гот+ов", "?", "З+амок", "Пот+ом", "ГОТ+ОВ"]  # custom_dict word: its stress, no classifier
    assert len(seen) == 1
    texts, hyps, counts = seen[0]
    assert counts == [2, 2, 2]
    assert hyps == ["г+отов", "гот+ов", "п+отом", "пот+ом", "г+отов", "гот+ов"]
    assert "<w>готов</w>" in texts[0] and "<w>потом</w>" in texts[2] and "<w>готов</w>" in texts[4]


def test_apply_stress_case_variants_and_fallbacks() -> None:
    from utils.text_normalizer import _apply_stress_case

    assert _apply_stress_case("Замок", "зам+ок") == "Зам+ок"  # initial capital
    assert _apply_stress_case("ЗАМОК", "з+амок") == "З+АМОК"  # all capitals
    assert _apply_stress_case("Острова", "+острова") == "+Острова"  # leading mark
    assert _apply_stress_case("Замок", "гот+ов") == "гот+ов"  # another word: returned as is
    assert _apply_stress_case("Замок", "зам+ки") == "зам+ки"  # same length, other letters
    assert _apply_stress_case("Замок", "з+амки") == "з+амки"
    assert _apply_stress_case("", "") == ""
    # lower-casing "İ" gives two characters: no letter-by-letter mapping, no IndexError
    assert _apply_stress_case("İ", "+i̇") == "+i̇"
    assert _apply_stress_case("İİ", "i̇+i̇") == "i̇+i̇"


class _WrongOmographModel:
    """Always picks the first variant and records what it was asked."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def classify(self, texts: list[str], hypotheses: list[str], counts: list[int]) -> list[str]:
        self.texts.extend(texts)
        out: list[str] = []
        offset = 0
        for n in counts:
            out.append(hypotheses[offset])
            offset += n
        return out


class _StressUsage:
    """Stress-usage predictor with one verdict for every word."""

    def __init__(self, verdict: str) -> None:
        self.verdict = verdict

    def predict_stress_usage(self, sentence: str) -> list[dict[str, str]]:
        return [{"entity": self.verdict}] * 64


class _NoYo:
    def predict_yo_homographs(self, sentence: str) -> list[dict[str, str]]:
        return [{"entity": "NO"}] * 64


class _NoAccentModel:
    def put_accent(self, word: str) -> str:
        return word


def _light_accentizer(verdict: str = "STRESS", custom: dict[str, str] | None = None) -> Any:
    """A real ``CaseAwareRUAccent`` with small tables and fake models (nothing is loaded)."""
    from utils.text_normalizer import CaseAwareRUAccent

    acc = CaseAwareRUAccent()
    acc.omographs = {"замок": ["з+амок", "зам+ок"], "готов": ["г+отов", "гот+ов"]}
    acc.accents = {"замок": "з+амок", "готов": "г+отов", "дверь": "дв+ерь", "старый": "ст+арый"}
    acc.custom_dict = {"замок": "зам+ок"} if custom is None else custom
    acc.accents.update(acc.custom_dict)
    acc.yo_words = {}
    acc.yo_homographs = {}
    acc.omograph_model = _WrongOmographModel()
    acc.stress_usage_predictor = _StressUsage(verdict)
    acc.yo_homograph_model = _NoYo()
    acc.accent_model = _NoAccentModel()
    return acc


def test_process_omographs_applies_the_custom_dict_itself() -> None:
    acc = _light_accentizer()
    tokens = ["Замок", "ЗАМОК", "замок", "Готов", "з+амок"]
    assert acc._process_omographs(tokens) == ["Зам+ок", "ЗАМ+ОК", "зам+ок", "Г+отов", "з+амок"]
    assert tokens == ["Замок", "ЗАМОК", "замок", "Готов", "з+амок"]
    # only "Готов" went to the classifier; the custom word never did
    assert len(acc.omograph_model.texts) == 2 and all("<w>готов</w>" in t for t in acc.omograph_model.texts)
    assert not any("<w>замок</w>" in t for t in acc.omograph_model.texts)


def test_process_omographs_without_tables() -> None:
    from utils.text_normalizer import CaseAwareRUAccent

    acc = _light_accentizer(custom={})
    assert acc._process_omographs(["Замок", "Дверь"]) == ["З+амок", "Дверь"]  # empty custom_dict: classifier decides
    acc.custom_dict = None
    assert acc._process_omographs(["Замок"]) == ["З+амок"]
    acc.omographs = {}
    assert acc._process_omographs(["Замок", "Готов"]) == ["Замок", "Готов"]
    acc.omographs = None
    acc.custom_dict = {"замок": "зам+ок"}
    assert acc._process_omographs(["Замок", "Готов"]) == ["Зам+ок", "Готов"]
    bare = CaseAwareRUAccent.__new__(CaseAwareRUAccent)  # neither attribute exists
    assert bare._process_omographs(["Замок", "?"]) == ["Замок", "?"]
    assert bare._process_omographs([]) == []


def test_process_all_keeps_the_custom_override_under_no_stress() -> None:
    acc = _light_accentizer("NO_STRESS")
    # NO_STRESS: nothing else is marked, the custom homograph still is (and in its own case)
    assert acc.process_all("Замок старый.") == "Зам+ок старый."
    assert acc.process_all("Старый замок, Готов?") == "Старый зам+ок, Г+отов?"
    assert not any("<w>замок</w>" in t for t in acc.omograph_model.texts)
    # the override is not something fill_dictionary_stress could give back: it skips homographs
    assert fill_dictionary_stress("Замок старый.", acc.accents, acc.omographs) == "Замок ст+арый."

    stressed = _light_accentizer("STRESS")
    assert stressed.process_all("Замок старый.") == "Зам+ок ст+арый."


def test_process_all_with_skip_regex_and_ruaccent_pass() -> None:
    acc = _light_accentizer("NO_STRESS")
    joined = acc.process_all(str(["Замок старый.", "Вот замок"]), skip_regex=r"[\[\],\"]")
    assert joined == "['Зам+ок старый.','Вот зам+ок']"  # RUAccent drops the space kept by the skipped comma
    assert acc.process_all("[Замок]", skip_regex=r"[\[\],\"]") == "[Зам+ок]"
    assert acc.process_all("Замок", skip_regex=r"[\[\],\"]") == "Зам+ок"  # nothing to skip

    rows = [{"index": 1, "_normalized_text": "Замок старый."}, {"index": 2, "_normalized_text": "Вот... Замок"}]
    assert [r["text"] for r in ruaccent_pass(rows, acc, batch_size=10)] == [["Зам+ок старый."], ["Вот... Зам+ок"]]
    stressed = _light_accentizer("STRESS")
    out = ruaccent_pass(rows, stressed, batch_size=10, per_cue=True)
    assert [r["text"] for r in out] == [["Зам+ок ст+арый."], ["Вот... Зам+ок"]]


def test_engine_stress_dictionary_beats_the_homograph_classifier(tmp_path: Any, monkeypatch: Any) -> None:
    import json

    import utils.text_normalizer as text_normalizer
    from voiceover.engine import VoskEngine

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    stress = tmp_path / "stress.json"
    stress.write_text(json.dumps({"dictionary": {"готов": "гот+ов"}, "sentences": {}}, ensure_ascii=False),
                      encoding="utf-8")
    module_dict = text_normalizer.cust_dict
    before = dict(module_dict)

    made: list[Any] = []

    def fake_load(device: str = "cpu") -> Any:
        acc = _light_accentizer("NO_STRESS", custom=module_dict)  # like the real loader: the shared object
        made.append(acc)
        return acc

    monkeypatch.setattr(text_normalizer, "_load_ruaccent", fake_load)
    engine = VoskEngine({"model_path": str(model_dir), "normalization": {"stress_dict": str(stress)}})
    prepared = engine.prepare([{"cue_id": "a", "index": 1, "text": ["Готов?"]},
                               {"cue_id": "b", "index": 2, "text": ["Он готов, а замок старый."]}])

    assert [row.normalization for row in prepared] == ["ok", "ok"]
    # the classifier would say "г+отов" (first variant) and NO_STRESS would drop a plain dictionary stress
    assert prepared[0].tts_text == "Гот+ов?"
    assert "гот+ов" in prepared[1].tts_text and "г+отов" not in prepared[1].tts_text
    acc = made[0]
    assert not any("<w>готов</w>" in t for t in acc.omograph_model.texts)
    assert any("<w>замок</w>" in t for t in acc.omograph_model.texts)  # other homographs still go to the classifier
    assert acc.custom_dict["готов"] == "гот+ов" and acc.accents["готов"] == "гот+ов"
    assert acc.custom_dict is not module_dict
    assert text_normalizer.cust_dict is module_dict and module_dict == before and "готов" not in module_dict
    assert engine.identity()["normalization"]["prepare_version"] == 4
