import json
import ast
import logging
import re
from typing import Any, Callable, Dict, List

from ruaccent import RUAccent
from runorm import RUNorm

log = logging.getLogger(__name__)


DEFAULT_BATCH_SIZE = 10
DEFAULT_SEPARATOR = " мемы-квадробер "


cust_dict = {
    "аганоа": "аган+оа",
    "санаапу": "сан+аапу",
    "вавау": "вав+ау",
    "дэз": "д+эз",
    "кюча": "к+юча",
    "огакор": "ог+акор",
}


class ProtectedNameRUNorm(RUNorm):
    """Protect Кэт and ellipsis boundaries only during abbreviation expansion."""

    def proccess_abbr(self, text: str) -> str:
        parts = re.split(r"(\.{2,}|…)", text)
        if len(parts) > 1:
            # Ellipses are punctuation boundaries, not learned abbreviations.
            return "".join(part if i % 2 or not part.strip() else self.proccess_abbr(part)
                           for i, part in enumerate(parts))
        punctuation = '.,!?;:«»"\'…()[]{}'
        spans: List[tuple[int, int]] = []
        for match in re.finditer(r"(?<!\w)кэт(?!\w)", text, flags=re.IGNORECASE):
            start, end = match.span()
            while start > 0 and text[start - 1] in punctuation:
                start -= 1
            while end < len(text) and text[end] in punctuation:
                end += 1
            spans.append((start, end))
        if not spans:
            return super().proccess_abbr(text)

        tags = [dict(tag) for tag in self.tagger(text)]
        previous_end = 0
        for tag in tags:
            start, end, word = tag.get("start"), tag.get("end"), tag.get("word")
            if (type(start) is not int or type(end) is not int
                    or not previous_end <= start < end <= len(text) or not isinstance(word, str)
                    or re.sub(r"\s+", "", word.removeprefix("##")).casefold()
                    != re.sub(r"\s+", "", text[start:end]).casefold()):
                raise ValueError("RUNorm name protection requires valid source-bound tag offsets/words")
            previous_end = end
            overlaps = [(left, right) for left, right in spans if start < right and end > left]
            if overlaps:
                if not any(left <= start < end <= right for left, right in overlaps):
                    raise ValueError("RUNorm tag crosses protected name and unrelated source text")
                tag["entity_group"] = "PLAIN"
                tag["word"] = text[start:end]
            elif tag["entity_group"] not in {"PLAIN", "TIME"}:
                tag["entity_group"] = "TAG"

        prompt, current, counter = "", 0, 0
        for tag in self.process_tags(tags):
            prompt += text[current:tag["start"]]
            if tag["entity_group"] == "TAG":
                prompt += f"[{tag['word']}]<extra_id_{counter}>"
                counter += 1
            else:
                prompt += text[tag["start"]:tag["end"]]
            current = tag["end"]
        prompt += text[current:]
        return self.construct_answer(prompt, self.predict_abbr(prompt)) if counter else text


def _load_runorm(device: str = "cpu") -> RUNorm:
    normalizer = ProtectedNameRUNorm()
    normalizer.load(workdir="./runorm_cache", model_size="big", device=device)
    return normalizer


def _apply_stress_case(original: str, stressed: str) -> str:
    """Copy '+' stress marks (and ё spelling) from lower-case ``stressed`` onto ``original`` preserving case.

    ``stressed`` comes back unchanged when it is not the same word (modulo е/ё), or when lower-casing
    changes the length ("\u0130" -> "i\u0307"), so the marks cannot be mapped letter by letter.
    """
    plain = stressed.replace("+", "")
    if len(plain) != len(original) or plain.lower().replace("ё", "е") != original.lower().replace("ё", "е"):
        return stressed
    out: List[str] = []
    index = 0
    for ch in stressed:
        if ch == "+":
            out.append("+")
        else:
            src = original[index]
            out.append(ch.upper() if ch.lower() == "ё" and src.isupper() else (ch if ch.lower() == "ё" else src))
            index += 1
    return "".join(out)


def _has_valid_single_stress(word: str, candidate: str) -> bool:
    """True when ``candidate`` is ``word`` with exactly one '+' placed before a vowel."""
    if candidate.count("+") != 1 or candidate.replace("+", "") != word:
        return False
    position = candidate.index("+")
    return position + 1 < len(candidate) and candidate[position + 1] in _VOWELS


# Common Russian compound prefixes that often draw a secondary stress mark from neural models
# (e.g. "с+уперс+ила"), while the primary stress belongs to the following root ("суперс+ила").
_COMPOUND_PREFIXES = (
    "супер", "мега", "анти", "гипер", "ультра", "экстра", "мини", "микро", "макро",
    "мульти", "псевдо", "квази", "видео", "аудио", "фото", "авто", "кино", "теле",
    "радио", "электро",
)


def _marked_vowel_positions(word: str, candidate: str) -> List[int]:
    """Plain-text indices of vowels immediately preceded by '+' in ``candidate``."""
    if candidate.replace("+", "") != word:
        return []
    positions: List[int] = []
    plain_pos = 0
    for i, ch in enumerate(candidate):
        if ch == "+":
            if i + 1 < len(candidate) and candidate[i + 1] in _VOWELS:
                positions.append(plain_pos)
        else:
            plain_pos += 1
    return positions


def _best_vowel_stress(
    accent_model: Any,
    word: str,
    marked_positions: List[int] | None = None,
) -> str | None:
    """Pick the single highest-probability primary-stress vowel from RUAccent's ONNX accent model.

    Used only when ``accent_model.put_accent(word)`` produces zero '+' marks (every vowel fell
    below RUAccent's 0.55 threshold, e.g. "батока", "контакс") or multiple '+' marks (two vowels
    crossed 0.55, e.g. "Д+ев+ином", "с+уперс+ила"). For compound words where both a prefix and the
    root crossed 0.55 (``marked_positions``), prefers the marked root vowel over the secondary
    prefix stress. Returns None if the model is a test stub or tokenization does not align 1-to-1
    with characters.
    """
    if not (hasattr(accent_model, "session") and hasattr(accent_model, "tokenizer")
            and hasattr(accent_model, "id2label")):
        return None
    id2label = accent_model.id2label
    primary_ids = [int(k) for k, v in id2label.items() if v not in ("NO", "STRESS_SECONDARY")]
    if not primary_ids:
        return None
    lower = word.lower()
    if len(lower) != len(word):
        return None
    vowel_positions = [idx for idx, ch in enumerate(word) if ch in _VOWELS]
    if len(vowel_positions) < 2:
        return None

    candidates = vowel_positions
    if marked_positions and len(marked_positions) >= 2:
        prefix = next((p for p in _COMPOUND_PREFIXES if lower.startswith(p) and len(lower) > len(p)), None)
        if prefix is not None:
            root_marks = [idx for idx in marked_positions if idx >= len(prefix)]
            if root_marks:
                candidates = root_marks

    import numpy as np

    inputs = {k: v.astype(np.int64) for k, v in accent_model.tokenizer(lower, return_tensors="np").items()}
    input_ids = inputs.get("input_ids")
    if input_ids is None or input_ids.ndim != 2 or input_ids.shape[1] != len(word) + 2:
        return None
    outputs = accent_model.session.run(None, inputs)
    output_names = {out.name: idx for idx, out in enumerate(accent_model.session.get_outputs())}
    if "logits" not in output_names:
        return None
    logits = outputs[output_names["logits"]][0]
    if logits.shape[0] != len(word) + 2:
        return None
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    best_idx = max(candidates, key=lambda idx: float(sum(probs[idx + 1, pid] for pid in primary_ids)))
    return word[:best_idx] + "+" + word[best_idx:]


def _collapse_multiple_stress(word: str, candidate: str) -> str:
    """Keep one valid '+' before a vowel when a stub accent model emitted multiple '+'."""
    marks = _marked_vowel_positions(word, candidate)
    if not marks:
        return candidate
    lower = word.lower()
    prefix = next((p for p in _COMPOUND_PREFIXES if lower.startswith(p) and len(lower) > len(p)), None)
    if prefix is not None:
        root_marks = [idx for idx in marks if idx >= len(prefix)]
        if root_marks:
            return word[:root_marks[0]] + "+" + word[root_marks[0]:]
    return word[:marks[0]] + "+" + word[marks[0]:]


# Upstream RUAccent dictionary / homograph table fixes verified against standard Russian orthoepy:
# 1. Words whose upstream omographs list omits their ONLY standard form (guaranteed wrong otherwise):
#    поняла, подняла, налила, долила, наняла, принялась, принялось.
# 2. Non-homograph words polluted in upstream omographs with colloquial/illiterate stresses.
#    True homographs (спала, начала, начал, лазанья/лазанье, велики, ...) stay in omographs.
# 3. Inflected forms of "тонущий" whose upstream accents entry wrongly stresses "-ущ-".
_RUACCENT_ACCENT_FIXES: Dict[str, str] = {
    # Missing standard stress in upstream omographs
    "поняла": "понял+а",
    "подняла": "поднял+а",
    "налила": "налил+а",
    "долила": "долил+а",
    "наняла": "нанял+а",
    "принялась": "принял+ась",
    "принялось": "принял+ось",
    # Non-homograph feminine past -ла verbs (спала, драла intentionally excluded: true homographs)
    "взяла": "взял+а",
    "дала": "дал+а",
    "звала": "звал+а",
    "ждала": "ждал+а",
    "брала": "брал+а",
    "врала": "врал+а",
    "клала": "кл+ала",
    "крала": "кр+ала",
    "послала": "посл+ала",
    "рвала": "рвал+а",
    "ткала": "ткал+а",
    # Non-homograph past reflexive / prefixed verbs polluted with colloquial stresses
    "добралась": "добрал+ась",
    "добрались": "добрал+ись",
    "собралась": "собрал+ась",
    "собрались": "собрал+ись",
    "разобралась": "разобрал+ась",
    "разобрались": "разобрал+ись",
    "подобралась": "подобрал+ась",
    "подобрались": "подобрал+ись",
    "забрались": "забрал+ись",
    "набрались": "набрал+ись",
    "пробрались": "пробрал+ись",
    "убрались": "убрал+ись",
    "отобрались": "отобрал+ись",
    "прибрались": "прибрал+ись",
    "перебрались": "перебрал+ись",
    "понял": "п+онял",
    "поняли": "п+оняли",
    "принял": "пр+инял",
    "приняли": "пр+иняли",
    "принялись": "принял+ись",
    "занял": "з+анял",
    "заняли": "з+аняли",
    "занялась": "занял+ась",
    "занялись": "занял+ись",
    "началась": "начал+ась",
    "началось": "начал+ось",
    "взялась": "взял+ась",
    "взялись": "взял+ись",
    "дались": "дал+ись",
    # Classic single-meaning orthoepy traps polluted in upstream omographs
    "звонит": "звон+ит",
    "звонят": "звон+ят",
    "позвонит": "позвон+ит",
    "позвонишь": "позвон+ишь",
    "позвонят": "позвон+ят",
    "позвоним": "позвон+им",
    "позвоните": "позвон+ите",
    "включим": "включ+им",
    "красивее": "крас+ивее",
    "красивей": "крас+ивей",
    "торты": "т+орты",
    "тортов": "т+ортов",
    "тортам": "т+ортам",
    "тортами": "т+ортами",
    "тортах": "т+ортах",
    "шарфы": "ш+арфы",
    "шарфов": "ш+арфов",
    "банты": "б+анты",
    "краны": "кр+аны",
    "договор": "догов+ор",
    "договоры": "догов+оры",
    "баловать": "балов+ать",
    "балует": "бал+ует",
    "балуешь": "бал+уешь",
    "балуют": "бал+уют",
    "балуем": "бал+уем",
    "балуете": "бал+уете",
    "обеспечение": "обесп+ечение",
    "щавель": "щав+ель",
    "сливовый": "сл+ивовый",
    "донельзя": "дон+ельзя",
    "братаны": "братан+ы",
    "братанам": "братан+ам",
    # Wrong stress in upstream accents table
    "тонущий": "т+онущий",
    "тонущего": "т+онущего",
    "тонущему": "т+онущему",
    "тонущим": "т+онущим",
    "тонущем": "т+онущем",
    "тонущая": "т+онущая",
    "тонущую": "т+онущую",
    "тонущей": "т+онущей",
    "тонущие": "т+онущие",
    "тонущих": "т+онущих",
    "тонущими": "т+онущими",
}

# True homographs whose upstream variant list contains a broken or non-standard option.
_RUACCENT_OMOGRAPH_FIXES: Dict[str, List[str]] = {
    "велики": ["в+елики", "велик+и"],  # upstream had ['в+елики', 'вел+ики'], omitting велик+и
    "начала": ["нач+ала", "начал+а"],  # upstream had ['н+ачала', 'нач+ала', 'начал+а']
}


def _patch_ruaccent_tables(accentizer: RUAccent) -> None:
    """Fix known broken entries in RUAccent's bundled ``accents`` and ``omographs`` tables.

    Any key already present in ``custom_dict`` keeps its project override untouched.
    """
    custom: Dict[str, str] = getattr(accentizer, "custom_dict", None) or {}
    accents: Dict[str, str] | None = getattr(accentizer, "accents", None)
    omographs: Dict[str, List[str]] | None = getattr(accentizer, "omographs", None)
    if accents is not None:
        for word, stressed in _RUACCENT_ACCENT_FIXES.items():
            if word not in custom:
                accents[word] = stressed
    if omographs is not None:
        for word in _RUACCENT_ACCENT_FIXES:
            if word not in custom:
                omographs.pop(word, None)
        for word, variants in _RUACCENT_OMOGRAPH_FIXES.items():
            if word not in custom:
                omographs[word] = list(variants)


class CaseAwareRUAccent(RUAccent):
    """Resolve homographs regardless of initial capitalization.

    Upstream ``RUAccent._process_omographs`` queries ``self.omographs.get(word)`` with raw case
    against a lower-case table, so capitalized sentence-initial homographs ("Готов?", "Порой...",
    "Кому...", "Стоит...") skip the classifier and fall back to an arbitrary single dictionary
    stress ("Г+отов?", "П+орой", "К+ому"). Lower-casing the lookup and the ``<w>...</w>`` focus
    token matches how the classifier was trained while keeping the original word casing.

    Precedence: a word in ``custom_dict`` (the module's ``cust_dict`` plus the approved
    ``stress.json`` dictionary that ``voiceover/engine.py`` adds) gets its stress right here, in
    any letter case. So such an override wins over the homograph classifier, and it also survives
    a ``NO_STRESS`` verdict of the stress-usage predictor, which would otherwise leave the word
    unmarked (``fill_dictionary_stress`` does not mark homographs either).

    Unknown words guessed by ``accent_model`` are normalized through ``guess_stress`` so each
    multi-vowel word without "ё" receives exactly one '+' mark instead of zero (sub-threshold
    words like "батока") or two ("Д+ев+ином", "с+уперс+ила").
    """

    def guess_stress(self, word: str) -> str:
        """Predict exactly one '+' stress mark for an unknown multi-vowel Cyrillic word."""
        if "+" in word or "ё" in word.lower() or sum(ch in _VOWELS for ch in word) < 2:
            return word
        accent_model = getattr(self, "accent_model", None)
        if accent_model is None:
            return word
        raw = accent_model.put_accent(word)
        if _has_valid_single_stress(word, raw):
            return raw
        marked = _marked_vowel_positions(word, raw) if raw.count("+") > 1 else None
        best = _best_vowel_stress(accent_model, word, marked_positions=marked)
        if best is not None:
            return best
        if raw.count("+") > 1:
            return _collapse_multiple_stress(word, raw)
        return raw

    def _process_accent(self, text: List[str], stress_usages: List[str]) -> List[str]:
        splitted_text = list(text)
        accents: Dict[str, str] = getattr(self, "accents", None) or {}
        for i, word in enumerate(splitted_text):
            if "+" in word:
                continue
            if i < len(stress_usages) and stress_usages[i] == "STRESS":
                lower_word = word.lower()
                stressed_word = accents.get(lower_word, lower_word)
                if stressed_word == lower_word and not self.has_punctuation(lower_word) and self.count_vowels(lower_word) > 1:
                    splitted_text[i] = self.guess_stress(word)
                elif stressed_word != lower_word:
                    splitted_text[i] = _apply_stress_case(word, stressed_word)
        return splitted_text

    def _process_omographs(self, text: List[str]) -> List[str]:
        splitted_text = list(text)
        found: List[Dict[str, Any]] = []
        hypotheses: List[List[str]] = []
        custom: Dict[str, str] = getattr(self, "custom_dict", None) or {}
        omographs: Dict[str, List[str]] = getattr(self, "omographs", None) or {}

        for i, word in enumerate(splitted_text):
            if "+" in word:
                continue
            lower = word.lower()
            if lower in custom:
                splitted_text[i] = _apply_stress_case(word, custom[lower])
                continue
            variants = omographs.get(lower)
            if variants:
                found.append({"word": word, "lower": lower, "variants": variants, "position": i})
                hypotheses.append(variants)

        if found:
            texts_batch: List[str] = []
            hypotheses_batch = [val for sublist in hypotheses for val in sublist]
            num_hypotheses = [len(v) for v in hypotheses]

            for item in found:
                position = item["position"]
                saved = splitted_text[position]
                splitted_text[position] = f" <w>{item['lower']}</w> "
                joined = self.delete_spaces_before_punc(" ".join(splitted_text))
                for _ in range(len(item["variants"])):
                    texts_batch.append(joined)
                splitted_text[position] = saved

            cls_batch = self.omograph_model.classify(texts_batch, hypotheses_batch, num_hypotheses)
            for cls_index, item in enumerate(found):
                position = item["position"]
                splitted_text[position] = _apply_stress_case(item["word"], cls_batch[cls_index])
        return splitted_text


def _load_ruaccent(device: str = "cpu") -> RUAccent:
    accentizer = CaseAwareRUAccent()
    accentizer.load(
        omograph_model_size="turbo3.1",
        use_dictionary=True,
        custom_dict=cust_dict,
        device=device,
    )
    _patch_ruaccent_tables(accentizer)
    # transformers 5 tokenizers return only the inputs they declare; the stress model's ONNX
    # graph also needs token_type_ids, which its character tokenizer does not declare.
    tokenizer = accentizer.accent_model.tokenizer
    if "token_type_ids" not in tokenizer.model_input_names:
        tokenizer.model_input_names = [*tokenizer.model_input_names, "token_type_ids"]
    return accentizer


def _word_tokens(text: str) -> List[str]:
    plain = text.replace("+", "").replace("\u0301", "").casefold().replace("ё", "е")
    return re.findall(r"[^\W\d_]+|\d+(?:[.,]\d+)*", plain)


def _check_lexical_invariant(before: str, after: str, *, stage: str, cue_index: Any) -> None:
    """Fail closed on letter changes, not a general semantic/number validator.

    RUNorm may expand digits/Latin input; already-written Russian words must stay
    unchanged. RUAccent may only change stress, case, punctuation and e/yo.
    """
    if not isinstance(after, str):
        raise ValueError(f"{stage} returned non-text at cue index {cue_index}")
    if stage == "RUNorm" and re.search(r"[A-Za-z]|\d", before):
        return
    old, new = _word_tokens(before), _word_tokens(after)
    if old != new:
        raise ValueError(f"{stage} lexical change at cue index {cue_index}: {old!r} -> {new!r}")


def replace_ellipsis(text: str) -> str:
    return text.replace("…", "...")


def restore_ellipsis(text: str) -> str:
    return text.replace("…", "...")


def normalize_subtitles_runorm_only(
    subtitles: List[Dict[str, Any]],
    normalizer: RUNorm,
    batch_size: int = DEFAULT_BATCH_SIZE,
    separator: str = DEFAULT_SEPARATOR,
) -> List[Dict[str, Any]]:
    processed: List[Dict[str, Any]] = []

    for i in range(0, len(subtitles), batch_size):
        chunk = subtitles[i : i + batch_size]

        original_texts: List[str] = []
        for sub in chunk:
            text_list = sub.get("text", []) or []
            if isinstance(text_list, list):
                joined = " ".join(text_list)
            else:
                joined = str(text_list)
            original_texts.append(joined)

        merged_text = separator.join(original_texts)
        normalized_merged = normalizer.norm(merged_text)

        parts = normalized_merged.split(separator)
        if len(parts) != len(chunk):
            parts = [normalizer.norm(t) for t in original_texts]

        for sub, original_text, norm_text in zip(chunk, original_texts, parts):
            _check_lexical_invariant(original_text, norm_text, stage="RUNorm", cue_index=sub.get("index"))
            new_sub = dict(sub)
            new_sub["text"] = [norm_text]
            processed.append(new_sub)

    return processed


def runorm_pass(
    subtitles: List[Dict[str, Any]],
    normalizer: RUNorm,
) -> List[Dict[str, Any]]:
    """Только RUNorm: нормализует text и добавляет временное поле _normalized_text.

    Используется как отдельный шаг или как часть общего пайплайна.
    """
    normalized_items: List[Dict[str, Any]] = []

    for item in subtitles:
        text_list = item.get("text", []) or []
        if isinstance(text_list, list):
            joined = " ".join(text_list)
        else:
            joined = str(text_list)

        no_ellipsis = replace_ellipsis(joined)
        norm_text = normalizer.norm(no_ellipsis)
        _check_lexical_invariant(joined, norm_text, stage="RUNorm", cue_index=item.get("index"))

        new_item = dict(item)
        new_item["_normalized_text"] = norm_text
        normalized_items.append(new_item)

    return normalized_items


_ELLIPSIS_RE = re.compile(r"(\.{3}|…)")
_LETTER_RE = re.compile(r"[^\W\d_]")


def accent_cue(accentizer: RUAccent, text: str) -> str:
    """RUAccent on one cue; the pieces between ellipses go alone: after "..." RUAccent stresses
    almost nothing ("Это... стр+ашно" came out "+Это... страшно", "около... тридцати часов")."""
    return "".join(accentizer.process_all(part) if _LETTER_RE.search(part) and not _ELLIPSIS_RE.fullmatch(part)
                   else part for part in _ELLIPSIS_RE.split(text))


_WORD_RE = re.compile(r"[А-Яа-яЁё+]+")
_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


def fill_dictionary_stress(
    text: str,
    accents: Dict[str, str],
    omographs: Dict[str, Any],
    fallback: Callable[[str], str] | None = None,
) -> str:
    """The dictionary stress for words RUAccent left unmarked (its stress-usage predictor drops it
    on words said weakly: "это", "или", "сразу", "слишком"), so no TTS engine guesses them.

    Homographs stay unmarked, and so does a word whose stress genuinely moved onto a preceding
    stressed preposition/particle (``MOVED_STRESS``, whitespace-separated: "н+е было", "н+а пол").
    Unstressed function words ("обо") and hyphen particles ("вс+ё-таки", "кое-чт+о") stay unmarked
    too: ``unstress_function_words`` took their stress off before this runs.

    When ``fallback`` is provided (e.g. ``CaseAwareRUAccent.guess_stress``), unknown multi-vowel
    words not in ``accents`` or ``omographs`` also get a single neural stress mark.
    """
    out: List[str] = []
    last = 0
    previous = ""
    for match in _WORD_RE.finditer(text):
        word = match.group()
        gap = text[last:match.start()]
        out.append(gap)
        key = word.lower()
        after_hyphen = gap.endswith("-")  # "всё-таки"
        before_hyphen = text[match.end():match.end() + 1] == "-"  # "кое-что"
        unstressed = (key in UNSTRESSED_WORDS
                      or (after_hyphen and key in HYPHEN_SUFFIXES)
                      or (before_hyphen and key in HYPHEN_PREFIXES))
        last = match.end()
        eligible = (sum(ch in _VOWELS for ch in word) >= 2 and "+" not in word
                    and "ё" not in key and key not in omographs and not unstressed)
        prev_plain = previous.replace("+", "").lower()
        moved = ("+" in previous and bool(gap) and not gap.strip()
                 and key in MOVED_STRESS.get(prev_plain, frozenset()))
        if eligible and not moved:
            form = accents.get(key)
            if form and form.count("+") == 1 and form.replace("+", "") == key:
                position = form.index("+")
                word = word[:position] + "+" + word[position:]
            elif form is None and fallback is not None:
                try:
                    guessed = fallback(word)
                except Exception as exc:  # noqa: BLE001 - isolate optional neural fallback per word
                    log.warning("fill_dictionary_stress fallback failed for %r: %s", word, exc)
                else:
                    if isinstance(guessed, str) and _has_valid_single_stress(word, guessed):
                        word = guessed
        out.append(word)
        previous = word
    out.append(text[last:])
    return "".join(out)


# Short words that take no stress of their own. RUAccent's dictionary marks them ("н+а", "н+е"), and the marked ones it keeps are
# heard: "н+а моём плот+у". The pairs below really move the stress onto the short word, so they stay.
UNSTRESSED_WORDS = frozenset("на не по за до из от об обо ни но же ли бы во со ко под над без для про при".split())
MOVED_STRESS = {
    "не": frozenset("был было были дан дано дал дали жил жили пил пили взял брал отдал начал за на о с у к".split()),
    "ни": frozenset("за на с у к о при в".split()),
    "на": frozenset("берег пол ночь день год дом руку руки голову спину ногу ноги воду гору зиму сторону".split()),
    "за": frozenset("город ногу ноги руку руки голову волосы зиму душу".split()),
    "по": frozenset("полю морю лесу городу миру двое трое".split()),
    "под": frozenset("гору ноги руку руки вечер".split()),
    "без": frozenset("вести толку году".split()),
    "до": frozenset("смерти ночи дому".split()),
    "из": frozenset("дому лесу виду".split()),
}


HYPHEN_SUFFIXES = frozenset("нибудь либо то ка таки".split())  # carry no stress after a hyphen (кто-нибудь)
HYPHEN_PREFIXES = frozenset("кое кой".split())  # nor before one (кое-что)


def unstress_function_words(text: str) -> str:
    """Stress marks off the short words that take none ("н+а моём" -> "на моём"), unless the stress really moved
    onto them ("н+е было", "н+а берег"), and off the particles of hyphenated words ("кт+о-ниб+удь" -> "кт+о-нибудь",
    "к+ое-чт+о" -> "кое-чт+о"). Run before ``fill_dictionary_stress``, which then marks the next word."""
    matches = list(_WORD_RE.finditer(text))
    out: List[str] = []
    last = 0
    for i, match in enumerate(matches):
        word = match.group()
        plain = word.replace("+", "").lower()
        next_match = matches[i + 1] if i + 1 < len(matches) else None
        gap_to_next = text[match.end():next_match.start()] if next_match is not None else ""
        following = (next_match.group().replace("+", "").lower()
                     if next_match is not None and gap_to_next and not gap_to_next.strip() else "")
        out.append(text[last:match.start()])
        last = match.end()
        after_hyphen = text[max(0, match.start() - 1):match.start()] == "-"
        before_hyphen = text[match.end():match.end() + 1] == "-"
        particle = (after_hyphen and plain in HYPHEN_SUFFIXES) or (before_hyphen and plain in HYPHEN_PREFIXES)
        out.append(word.replace("+", "") if "+" in word and (particle or (
            plain in UNSTRESSED_WORDS and following not in MOVED_STRESS.get(plain, frozenset()))) else word)
    out.append(text[last:])
    return "".join(out)


USER_STRESS_RE = re.compile(r"(?<=[А-Яа-яЁё])\+(?=[аеёиоуыэюяАЕЁИОУЫЭЮЯ])|(?<![\w+])\+(?=[аеёиоуыэюяАЕЁИОУЫЭЮЯ])")


def strip_user_stress(text: str) -> str:
    """The text without stress marks a person typed ("зам+ок" -> "замок"); "2+2" stays."""
    return USER_STRESS_RE.sub("", text)


def keep_user_stress(accented: str, user: str) -> str:
    """The accented text with the stress of every word the person marked ("зам+ок") put back.

    The person's words are found in order among the accented ones (number expansion may add
    words in between); a marked word gets the person's mark instead of RUAccent's.
    """
    def plain(word: str) -> str:
        return word.replace("+", "").casefold().replace("ё", "е")

    users = _WORD_RE.findall(user)
    if not any("+" in w for w in users):
        return accented
    out: List[str] = []
    last = position = 0
    for match in _WORD_RE.finditer(accented):
        word = match.group()
        found = next((j for j in range(position, len(users)) if plain(users[j]) == plain(word)), None)
        if found is not None:
            position = found + 1
            if "+" in users[found]:
                bare = word.replace("+", "")
                marks = [i - n for n, i in enumerate(i for i, ch in enumerate(users[found]) if ch == "+")]
                word = "".join(("+" if i in marks else "") + ch for i, ch in enumerate(bare))
        out.append(accented[last:match.start()] + word)
        last = match.end()
    return "".join(out) + accented[last:]


def ruaccent_pass(
    subtitles: List[Dict[str, Any]],
    accentizer: RUAccent,
    batch_size: int = DEFAULT_BATCH_SIZE,
    per_cue: bool = False,
) -> List[Dict[str, Any]]:
    """Только RUAccent: берёт _normalized_text, ставит ударения и записывает в text.

    Ожидает, что в элементах есть поле _normalized_text (как после runorm_pass).

    By default a batch goes to RUAccent as one string (the list's repr, split at ``[ ] , "``).
    ``per_cue``: every cue on its own instead (``accent_cue``, also apart at ellipses). The joined
    string loses stress: RUAccent then reads the pieces between commas and quotes apart, and the
    first word of a cue is glued to the repr's quote ("'Это"); on S51E01 2.9% of the words with 2+
    vowels came out with no stress at all (the first word of most cues, names the stress check had
    corrected, "только", "племя"), per cue 1.6%, per cue and apart at ellipses 1.4% (mostly words
    RUAccent's stress-usage predictor leaves unstressed: "это", "или", "сразу"; for TTS
    ``fill_dictionary_stress`` gives those their dictionary stress: 0.3% left).
    """
    items = [dict(it) for it in subtitles]
    if any(not isinstance(it.get("_normalized_text"), str) for it in items):
        raise ValueError("RUAccent requires each cue's bound RUNorm text")

    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        batch_texts = [it.get("_normalized_text", "") for it in batch]

        if per_cue:
            processed_texts = [accent_cue(accentizer, t) for t in batch_texts]
        else:
            batch_string = str(batch_texts)
            processed_batch_string = accentizer.process_all(batch_string, skip_regex=r"[\[\],\"]")
            try:
                processed_texts = ast.literal_eval(processed_batch_string)
            except (SyntaxError, ValueError):
                processed_texts = [accentizer.process_all(t) for t in batch_texts]

        if (not isinstance(processed_texts, list) or len(processed_texts) != len(batch)
                or any(not isinstance(text, str) for text in processed_texts)):
            raise ValueError(f"RUAccent malformed batch output for cue indices {[it.get('index') for it in batch]}")

        for j, processed_text in enumerate(processed_texts):
            text_with_ellipsis = restore_ellipsis(processed_text)
            _check_lexical_invariant(batch_texts[j], text_with_ellipsis,
                                     stage="RUAccent", cue_index=batch[j].get("index"))
            batch[j]["text"] = [text_with_ellipsis]

    # чистим временное поле и возвращаем итоговый список
    result: List[Dict[str, Any]] = []
    for item in items:
        new_item = dict(item)
        new_item.pop("_normalized_text", None)
        result.append(new_item)

    return result


def normalize_and_accent_subtitles(
    subtitles: List[Dict[str, Any]],
    normalizer: RUNorm,
    accentizer: RUAccent,
    batch_size: int = DEFAULT_BATCH_SIZE,
    separator: str = DEFAULT_SEPARATOR,
    per_cue: bool = False,
) -> List[Dict[str, Any]]:
    """Полный пайплайн: RUNorm -> RUAccent, возвращает новый список сабов.

    text всегда заменяется на список из одной строки, остальные поля не трогаются.
    ``per_cue``: RUAccent on every cue alone (see ``ruaccent_pass``).
    """
    normalized_items = runorm_pass(subtitles, normalizer)
    return ruaccent_pass(normalized_items, accentizer, batch_size=batch_size, per_cue=per_cue)


def normalize_json_file(
    input_path: str,
    output_path: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    separator: str = DEFAULT_SEPARATOR,
    norm_device: str = "cpu",
    accent_device: str = "CUDA",
    per_cue: bool = False,
) -> None:
    with open(input_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    normalizer = _load_runorm(device=norm_device)
    accentizer = _load_ruaccent(device=accent_device)
    transformed = normalize_and_accent_subtitles(
        data,
        normalizer,
        accentizer,
        batch_size=batch_size,
        separator=separator,
        per_cue=per_cue,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(transformed, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Normalize + accent Russian subtitles JSON (RUNorm + RUAccent)")
    parser.add_argument("input", help="Input JSON file path")
    parser.add_argument("output", help="Output JSON file path")
    parser.add_argument("batch_size", nargs="?", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--separator", dest="separator", default=DEFAULT_SEPARATOR, help="Separator between subtitles inside batch")
    parser.add_argument(
        "--accent-device",
        dest="accent_device",
        default="cpu",
        choices=["CPU", "CUDA", "cuda", "cpu"],
        help="Device for RUAccent",
    )
    parser.add_argument(
        "--norm-device",
        dest="norm_device",
        default="cpu",
        choices=["CUDA", "cuda", "CPU", "cpu"],
        help="Device for RUNorm",
    )

    parser.add_argument(
        "--accent-per-cue",
        dest="per_cue",
        action="store_true",
        help="RUAccent on every cue alone (slower; the joined batch leaves some words without stress)",
    )

    args = parser.parse_args()

    normalize_json_file(
        input_path=args.input,
        output_path=args.output,
        batch_size=args.batch_size,
        separator=args.separator,
        norm_device=args.norm_device,
        accent_device=args.accent_device,
        per_cue=args.per_cue,
    )
