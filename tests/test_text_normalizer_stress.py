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
    assert engine.identity()["normalization"]["prepare_version"] == 5


def test_fill_dictionary_stress_only_skips_true_moved_stress_pairs() -> None:
    accents = {
        "айленд": "+айленд",
        "айленда": "+айленда",
        "только": "т+олько",
        "было": "б+ыло",
        "сейчас": "сейч+ас",
        "берег": "б+ерег",
        "или": "+или",
    }
    # Non-preposition stressed one-syllable words and punctuation boundaries must NOT block filling
    assert fill_dictionary_stress("Р+од-Айленд и Р+од-Айленда.", accents, {}) == "Р+од-+Айленд и Р+од-+Айленда."
    assert fill_dictionary_stress("Н+ет, только он.", accents, {}) == "Н+ет, т+олько он."
    assert fill_dictionary_stress("Мн+е было стр+ашно.", accents, {}) == "Мн+е б+ыло стр+ашно."
    assert fill_dictionary_stress("Он вл+ез. Сейчас!", accents, {}) == "Он вл+ез. Сейч+ас!"
    assert fill_dictionary_stress("П+ять или ш+есть.", accents, {}) == "П+ять +или ш+есть."
    assert fill_dictionary_stress("Н+е, было кр+уто.", accents, {}) == "Н+е, б+ыло кр+уто."
    # Genuine whitespace-adjacent MOVED_STRESS pairs stay unmarked
    assert fill_dictionary_stress("н+е было, н+а берег", accents, {}) == "н+е было, н+а берег"
    # Punctuation also prevents unstress_function_words from keeping stress on "н+е" before ", было"
    assert unstress_function_words("Н+е, б+ыло кр+уто.") == "Не, б+ыло кр+уто."
    assert unstress_function_words("Н+е было.") == "Н+е было."


def test_fill_dictionary_stress_fallback_for_unknown_words() -> None:
    accents = {"это": "+это", "было": "б+ыло"}
    omographs = {"замок": ["з+амок", "зам+ок"]}
    seen: list[str] = []

    def fake_guess(word: str) -> str:
        seen.append(word)
        return {
            "Эртвью": "+Эртвью",
            "батока": "б+атока",
            "плохой": "пл+ох+ой",  # invalid (two '+'): must be rejected
            "битый": "б+иты",  # invalid (letters changed): must be rejected
            "согласный": "+согласный",  # invalid ('+' before consonant): must be rejected
        }.get(word, word)

    out = fill_dictionary_stress(
        "Это Эртвью, батока, замок, сёрфборд, плохой, битый, согласный, кт+о-нибудь.",
        accents,
        omographs,
        fallback=fake_guess,
    )
    assert out == "+Это +Эртвью, б+атока, замок, сёрфборд, плохой, битый, согласный, кт+о-нибудь."
    assert seen == ["Эртвью", "батока", "плохой", "битый", "согласный"]


def test_guess_stress_fixes_double_and_zero_stress_from_accent_model() -> None:
    import numpy as np

    from utils.text_normalizer import CaseAwareRUAccent

    class _FakeOutput:
        name = "logits"

    class _FakeTokenizer:
        def __call__(self, text: str, return_tensors: str = "np") -> dict[str, Any]:
            assert return_tensors == "np"
            return {"input_ids": np.zeros((1, len(text) + 2), dtype=np.int64)}

    class _FakeSession:
        def __init__(self, logits_by_len: dict[int, np.ndarray]) -> None:
            self.logits_by_len = logits_by_len
            self.calls = 0

        def get_outputs(self) -> list[_FakeOutput]:
            return [_FakeOutput()]

        def run(self, _: Any, inputs: dict[str, Any]) -> list[np.ndarray]:
            self.calls += 1
            seq_len = int(inputs["input_ids"].shape[1])
            return [self.logits_by_len[seq_len]]

    class _FakeOnnxAccentModel:
        id2label = {"0": "NO", "1": "STRESS_PRIMARY", "2": "STRESS_SECONDARY"}

        def __init__(self, raw_map: dict[str, str], logits_by_len: dict[int, np.ndarray]) -> None:
            self.raw_map = raw_map
            self.tokenizer = _FakeTokenizer()
            self.session = _FakeSession(logits_by_len)

        def put_accent(self, word: str) -> str:
            return self.raw_map[word]

    # "Девином" (len 7 -> seq 9): raw emits two '+', logits prefer 'и' (char idx 3 -> token 4)
    dev_logits = np.full((1, 9, 3), -5.0, dtype=np.float32)
    dev_logits[0, :, 0] = 5.0
    dev_logits[0, 1 + 1, 1] = 5.4  # 'е'
    dev_logits[0, 3 + 1, 1] = 6.2  # 'и' (higher primary prob)
    # "батока" (len 6 -> seq 8): raw emits zero '+', logits prefer 'а' (char idx 1 -> token 2)
    bat_logits = np.full((1, 8, 3), -5.0, dtype=np.float32)
    bat_logits[0, :, 0] = 1.0
    bat_logits[0, 1 + 1, 1] = 0.8  # 'а'
    bat_logits[0, 3 + 1, 1] = 0.2  # 'о'
    # "суперсила" (len 9 -> seq 11): raw emits two '+' ("с+уперс+ила"); even if prefix 'у' scores
    # slightly higher than root 'и', compound-prefix guard prefers the marked root vowel ('и')
    sup_logits = np.full((1, 11, 3), -5.0, dtype=np.float32)
    sup_logits[0, :, 0] = 1.0
    sup_logits[0, 1 + 1, 1] = 2.4  # 'у' in prefix "супер"
    sup_logits[0, 6 + 1, 1] = 2.3  # 'и' in root "сила"

    acc = _light_accentizer("STRESS", custom={})
    acc.accent_model = _FakeOnnxAccentModel(
        raw_map={"Девином": "Д+ев+ином", "батока": "батока", "Эртвью": "+Эртвью", "суперсила": "с+уперс+ила"},
        logits_by_len={9: dev_logits, 8: bat_logits, 11: sup_logits},
    )
    assert acc.guess_stress("Эртвью") == "+Эртвью"
    assert acc.accent_model.session.calls == 0  # fast path: single valid '+' skips extra ONNX pass
    assert acc.guess_stress("Девином") == "Дев+ином"
    assert acc.guess_stress("батока") == "б+атока"
    assert acc.guess_stress("суперсила") == "суперс+ила"
    assert acc.accent_model.session.calls == 3
    assert acc.guess_stress("сёрфборд") == "сёрфборд"  # unknown 'ё' word is never given a second stress
    assert acc.process_all("Девином, батока, суперсила и сёрфборд.") == "Дев+ином, б+атока, суперс+ила и сёрфборд."
    # _process_accent preserves casing on capitalized and ALL-CAPS dictionary words
    assert acc._process_accent(["Дверь", "ДВЕРЬ", "Старый"], ["STRESS", "STRESS", "STRESS"]) == [
        "Дв+ерь", "ДВ+ЕРЬ", "Ст+арый",
    ]

    # Stub model without .session emitting double '+' still collapses to a single valid '+'
    class _DoubleStub:
        def put_accent(self, word: str) -> str:
            return {"Девином": "Д+ев+ином", "суперсила": "с+уперс+ила"}.get(word, word)

    stub_acc = CaseAwareRUAccent()
    stub_acc.accent_model = _DoubleStub()
    assert stub_acc.guess_stress("Девином") == "Д+евином"
    assert stub_acc.guess_stress("суперсила") == "суперс+ила"


def test_patch_ruaccent_tables_fixes_broken_entries_and_keeps_true_homographs() -> None:
    from utils.text_normalizer import (
        _RUACCENT_ACCENT_FIXES,
        _RUACCENT_OMOGRAPH_FIXES,
        _has_valid_single_stress,
        _patch_ruaccent_tables,
    )

    for word, stressed in _RUACCENT_ACCENT_FIXES.items():
        assert _has_valid_single_stress(word, stressed), f"invalid accent fix: {word!r} -> {stressed!r}"
    for word, variants in _RUACCENT_OMOGRAPH_FIXES.items():
        assert len(variants) >= 2 and len(set(variants)) == len(variants)
        assert all(_has_valid_single_stress(word, v) for v in variants), f"invalid omograph fix: {word!r} -> {variants!r}"
    # True homographs must stay out of _RUACCENT_ACCENT_FIXES
    for true_homograph in ("спала", "драла", "начал", "начала", "велики", "лазанья", "лазанье", "лазанью", "замок"):
        assert true_homograph not in _RUACCENT_ACCENT_FIXES

    acc = _light_accentizer("STRESS", custom={"добрались": "добр+ались"})
    acc.accents.update({"поняла": "понял+а", "добрались": "добр+ались", "тонущих": "тон+ущих"})
    acc.omographs.update({
        "поняла": ["п+оняла", "пон+яла"],
        "добрались": ["добр+ались", "добрал+ись"],
        "велики": ["в+елики", "вел+ики"],
        "начала": ["н+ачала", "нач+ала", "начал+а"],
        "спала": ["сп+ала", "спал+а"],
        "лазанью": ["л+азанью", "лаз+анью"],
        "драла": ["др+ала", "драл+а"],
    })
    _patch_ruaccent_tables(acc)
    assert acc.accents["поняла"] == "понял+а" and "поняла" not in acc.omographs
    assert acc.accents["добрались"] == "добр+ались"  # custom_dict takes precedence over table patch
    assert acc.accents["тонущих"] == "т+онущих"
    assert acc.omographs["велики"] == ["в+елики", "велик+и"]
    assert acc.omographs["начала"] == ["нач+ала", "начал+а"]  # noun "с самого нач+ала" + verb "она начал+а"
    assert acc.omographs["спала"] == ["сп+ала", "спал+а"]
    assert acc.omographs["лазанью"] == ["л+азанью", "лаз+анью"]
    assert acc.omographs["драла"] == ["др+ала", "драл+а"]


def test_engine_prepare_uses_guess_stress_fallback_and_isolates_errors(tmp_path: Any, monkeypatch: Any) -> None:
    import utils.text_normalizer as text_normalizer
    from voiceover.engine import VoskEngine

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    class _FlakyGuessModel:
        def put_accent(self, word: str) -> str:
            if word == "Бумслово":
                raise RuntimeError("onnx failed")
            return "+Эртвью" if word == "Эртвью" else word

    def fake_load(device: str = "cpu") -> Any:
        acc = _light_accentizer("NO_STRESS", custom={})
        acc.accents["только"] = "т+олько"
        acc.accents["не"] = "н+е"
        acc.accent_model = _FlakyGuessModel()
        return acc

    monkeypatch.setattr(text_normalizer, "_load_ruaccent", fake_load)
    engine = VoskEngine({"model_path": str(model_dir)})
    prepared = engine.prepare([
        {"cue_id": "a", "index": 1, "text": ["Бумслово старый."]},
        {"cue_id": "b", "index": 2, "text": ["Эртвью старый."]},
    ])
    # Fallback failure on cue 1 is isolated: cue 1 keeps its dictionary stress, cue 2 gets fallback
    assert [row.normalization for row in prepared] == ["ok", "ok"]
    assert prepared[0].tts_text == "Бумслово ст+арый."
    assert prepared[1].tts_text == "+Эртвью ст+арый."

    # With unstress_function_words=False, "н+е" before a non-MOVED_STRESS word must NOT block filling
    engine_no_unstress = VoskEngine({
        "model_path": str(model_dir),
        "normalization": {"unstress_function_words": False},
    })
    assert fill_dictionary_stress("н+е только", {"только": "т+олько"}, {}) == "н+е т+олько"
    prepared2 = engine_no_unstress.prepare([{"cue_id": "c", "index": 3, "text": ["Не только старый."]}])
    assert prepared2[0].tts_text == "Не т+олько ст+арый."
