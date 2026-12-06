"""Lines that are no dialogue: non-speech events ("[laughter]", "(applause)", "♪ ... ♪") and the opening / ending.

Both are policies of a show profile (``stt.shows``: ``preserve_non_speech``, ``skip_op_ed``). They only mark lines:
``stt.dub`` leaves the marked lines unvoiced (the original sound stays audible under the voice-over) and ``stt.crowd``
never turns them into generated shouts. No time is ever moved: an opening that is skipped keeps every later line at its
absolute time on the video and in the subtitles.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

# Words of a sound, action or caption description in parentheses ("(laughs)", "(camera whirs)", "(ON TV)"): English
# SDH vocabulary and its Russian equivalents. Square / CJK brackets need no words: a whole line in them is never said.
# Stems are kept narrow on purpose: "(blue pants)", "(explore the island)", "(roughly speaking)", "(лайк)",
# "(ударение)", "(громадный)" are words somebody says.
_LANGUAGE = r"(?:(?!these\b)\w+(?:ish|ese|ian)|english|french|greek|dutch|thai|hebrew|arabic|hindi|swahili|alien|foreign)"
_SOUND_WORDS = (
    # people: voice and breath
    r"laugh\w*|chuckl\w*|giggl\w*|snicker\w*|applau\w*|cheer\w*|clap\w*|music|musical\s+\w+|sing|sings|singing|"
    r"songs?|humm\w*|hums|whistl\w*|scream\w*|shriek\w*|gasp\w*|sigh\w*|groan\w*|cry|cries|crying|sob|sobs|sobbing|"
    r"cough\w*|sniff\w*|snort\w*|snore[sd]?|snoring|grunt\w*|pant|panting|^pants$|pants\s+(?:heavily|hard|loudly)|"
    r"crowd\w*|audience|indistinct\w*|inaudible|chatter\w*|murmur\w*|mutter\w*|mumbl\w*|whoop\w*|bellow\w*|"
    r"yelp\w*|moan\w*|vomit\w*|retch\w*|breath\w*|inhal\w*|exhal\w*|yell\w*|shout\w*|whisper\w*|squeal\w*|"
    r"whimper\w*|hiccup\w*|gulp\w*|stammer\w*|stutter\w*|grumbl\w*|scoff\w*|exclaim\w*|wail\w*|throat|"
    rf"speak(?:s|ing)\s+(?:in|on|over|indistinctly|softly|quietly|faintly|{_LANGUAGE})|in\s+{_LANGUAGE}|"
    # things and animals
    r"silence|static|beep\w*|theme(?:\s+(?:song|music))?|(?:opening|ending)\s+(?:theme|song|credits|music)|"
    r"bell|bells|thunder\w*|explod\w*|explosions?|footsteps?|door\w*|knock\w*|phones?|ring|rings|ringing|"
    r"whirr?\w*|ding|dings|dinging|growl\w*|roar\w*|meow\w*|purr\w*|click\w*|creak\w*|squeak\w*|crash\w*|hiss\w*|"
    r"whin\w*|rumbl\w*|thud\w*|pounding|whoosh\w*|siren\w*|gunshots?|gunfire|gun\s+cocks|fires|firing|shutter|"
    r"horns?|honk\w*|engines?|tires?|screech\w*|rustl\w*|crack\w*|crunch\w*|bark\w*|howl\w*|splash\w*|slam\w*|"
    r"bang\w*|buzz\w*|rattl\w*|clatter\w*|clank\w*|clang\w*|chime[sd]?|chiming|sizzl\w*|zing\w*|smack\w*|thump\w*|"
    r"beats|beating|blar\w*|drone\w*|echo\w*|"
    # captions and the narrator
    r"narrat\w*|voice\s*over|voiceover|megaphone|on\s+tv|on\s+radio|"
    r"over\s+(?:the\s+)?(?:radio|phone|p\.?\s?a\.?(?:\s+system)?|speaker\w*|intercom|loudspeaker)|"
    r"on\s+(?:the\s+)?(?:phone|speaker|intercom)|sdh|subtitle\w*|captions?|captioning|"
    # Russian
    r"звук\w*|звон\w*|визг\w*|грохот\w*|шипен\w*|шипит|гуд(?:ок|ка|ки|ит|ят|ение)\w*|рыч\w*|р[её]в|р[её]ва|р[её]вом|"
    r"рев[её]т|ревут|хруст\w*|шорох\w*|треск\w*|ла(?:й|я|ет|ют|ял\w*|янь\w*)|свист\w*|вдох\w*|выдох\w*|вздох\w*|"
    r"вздыха\w*|вздохн\w*|дыш\w*|дыхан\w*|шум\w*|(?:глух\w*\s+|звук\w*\s+)?удар(?:ы|ов|а)?|рвот\w*|сирен\w*|"
    r"выстрел\w*|ш[её]пот\w*|шепч\w*|мотор\w*|щ[её]лк\w*|щелч\w*|мяук\w*|мурлы\w*|крик\w*|крич\w*|вскрик\w*|"
    r"стон\w*|скрип\w*|смех\w*|сме[её]тся|смеются|смеясь|засмеял\w*|рассмеял\w*|хихик\w*|хохоч\w*|хохот\w*|"
    r"аплод\w*|музык\w*|писк\w*|шаги|шагов|шагами|субтитр\w*|для\s+глух\w*|на\s+\w+\s+языке|по\s+радио|"
    r"по\s+телевиз\w*|по\s+телефон\w*|говорит\s+по-\w+|за\s+кадр\w*|плач\w*|кашл\w*|откашл\w*|покашл\w*|"
    r"всхлип\w*|рыда\w*|стук\w*|хлоп(?:ок|ки|ает|ают|нул\w*)|топот\w*|гром(?:а|у|ом|е)?|взрыв\w*|кряхт\w*|ворч\w*|"
    r"бормоч\w*|бормот\w*|пробормот\w*|неразборчив\w*|тишин\w*|по[её]т|поют|пение|песн\w*|тяжело\s+дыш\w*"
)
_SOUND = re.compile(rf"(?<!\w)(?:{_SOUND_WORDS})(?!\w)", re.IGNORECASE)
# Japanese SDH cues matched as whole descriptions (never substrings inside sentences like "（電話して）", "（笑顔が好き）")
_JA_SOUND = re.compile(
    r"^(?:[\u3040-\u30ff\u4e00-\u9fff]{1,6}(?:の|が|で))?(?:"
    r"笑い声|笑い|笑|拍手|ため息|溜息|吐息|泣き声|泣く|叫び声|叫び|足音|音楽|小声で|小声|咳払い|咳|"
    r"歓声|ざわめき|ドア(?:の音|が開く|が閉まる|を叩く)?|電話(?:の音|が鳴る)?|チャイム|爆発|銃声|"
    r"サイレン|悲鳴|物音|鳴き声)$"
)
_SQUARE = re.compile(r"[\[【][^\]】]*[\]】]")
_PAREN = re.compile(r"[(（]([^()（）]*)[)）]")
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_EMPTY_TAG = re.compile(r"<(\w+)[^>]*>\s*</\1>")
_LEAD = re.compile(r"^\s*(?:[-–—]+|>>+)\s*")
_HASH_SONG = re.compile(r"^\s*#.*#\s*$", re.DOTALL)  # "# Happy birthday #", also over several lines
_MUSIC_SPAN = re.compile(r"[♪♫][^♪♫]*[♪♫]")
_NOTE = re.compile(r"[♪♫]")
_SPOKEN = re.compile(r"[^\W_]", re.UNICODE)  # a letter or a digit: "12:30", "10-4", "3, 2, 1!" are said
_HIDE = str.maketrans("()（）", "\x00\x01\x02\x03")  # parentheses of a kept aside, while nested ones are read
_SHOW = str.maketrans("\x00\x01\x02\x03", "()（）")
_LETTERS = re.compile(r"[^\W\d_]", re.UNICODE)
_BARE_LABEL = re.compile(r"^\s*(?:[-–—]\s*|>>+\s*)?[^\W\d_][\w .'’&-]{0,30}:\s*$")  # "Jeff:" with nothing said
# words of a parenthetical thought or aside ("(I have to find him.)", "(We're done)"): a sound description has none.
# Third person is fine in a cue ("(he sighs)", "(clears his throat)", "(music continues to play)", "(он смеётся)").
_SPEECH_WORDS = frozenset({
    "i", "i'm", "i'll", "i've", "i'd", "me", "my", "mine", "we", "we're", "we'll", "we've", "us", "our", "you",
    "you're", "you'll", "you've", "your", "it", "it's", "is", "are", "am", "was", "were", "will", "would", "should",
    "could", "can", "have", "has", "had", "do", "does", "did", "what", "why", "how", "who", "where", "when", "if",
    "not", "don't", "can't", "that", "this", "knows", "thinks", "wants", "needs", "means", "says", "gets", "goes",
    "likes", "loves", "hates", "feels", "seems",
    "я", "мне", "меня", "мой", "моя", "мы", "нас", "наш", "ты", "тебя", "тебе", "твой", "вы", "вас", "ваш", "это",
    "что", "как", "почему", "зачем", "где", "когда", "если", "не", "надо", "нужно", "должен", "должна",
})
_WORD = re.compile(r"[^\W\d_][\w'’]*", re.UNICODE)
_OP_ED_MARK = re.compile(r"^\s*[\[(（【]?\s*(?:op|ed|opening|ending|opening theme|ending theme|theme song|"
                         r"オープニング|エンディング)\s*[\])）】]?\s*$", re.IGNORECASE)
_OP_ED_TITLE = re.compile(r"^(?:op|ed|opening|ending|intro|outro|credits|opening credits|ending credits|"
                          r"opening theme|ending theme|theme song|オープニング|エンディング)\b", re.IGNORECASE)


def _text(record: dict[str, Any], key: str = "text_en") -> str:
    value = record.get(key, record.get("text"))
    return " ".join(value) if isinstance(value, list) else str(value or "")


def _plain(text: str) -> str:
    """Text without markup (HTML italics, ASS override blocks) and without a leading dialogue dash or ">>"."""
    return _LEAD.sub("", _TAGS.sub("", text)).strip()


def _is_sound_aside(inner: str) -> bool:
    """Whether the text inside parentheses describes a sound, an action or a caption, not a spoken thought or aside.

    It needs a word of a sound or caption ("laughs", "camera whirs", "he sighs", "DOG BARKING", "ENGLISH SDH",
    "(笑い声)"); capitals or an "-ing" ending alone prove nothing: "I HAVE TO FIND HIM.", "CIA", "Just kidding",
    "Nothing", "Good morning" are said. A "?" / "!" or a word of the first / second person ("I", "we", "you", "я",
    "мы") makes it speech before any sound word is looked at."""
    inner = " ".join(_TAGS.sub("", inner).split()).strip(" .,;:…")
    if not inner or not _LETTERS.search(inner):
        return False
    if "?" in inner or "!" in inner:
        return False
    words = [w.lower().replace("’", "'") for w in _WORD.findall(inner)]
    if not words or len(words) > 7 or any(w in _SPEECH_WORDS for w in words):
        return False
    return bool(_SOUND.search(inner) or _JA_SOUND.search(inner))


def unsung(text: str) -> str:
    """``text`` without what is sung: "♪ ... ♪" spans (over several lines too), a line that opens or closes with a
    lone note ("♪ When the night has come", "And the land is dark ♪": all sung) and "# ... #" songs. Words before a
    lone note in the middle stay ("Hello! ♪ la la" -> "Hello!"). Empty when nothing else is left."""
    if _HASH_SONG.match(_plain(text)):
        return ""
    out = _MUSIC_SPAN.sub(" ", text)
    lone = _NOTE.search(out)
    if lone is None:
        return out
    before, after = out[:lone.start()], out[lone.end():]
    if not _SPOKEN.search(_TAGS.sub("", before)) or not _SPOKEN.search(_TAGS.sub("", after)):
        return ""  # the line opens or closes with the note: the whole line is the song
    return before


def strip_non_speech_annotations(text: str) -> str:
    """The spoken words of a line without its inline sound descriptions and stage cues: every "[...]" / "【...】"
    block ("[WHISPERING] Are you suicidal?" -> "Are you suicidal?", "[ШЁПОТОМ] Жить надоело?" -> "Жить надоело?"),
    every parenthesized sound cue ("(laughs) That was close" -> "That was close"; "He said (I think) yes." stays) and
    what is sung (``unsung``). Empty when no letter or digit is left besides a bare speaker label ("Jeff: (laughs)",
    "- [SIGHS] - [COUGHS]", "[SIGHS]..."); digits are words ("[SIGHS] 12:30" -> "12:30"). A line without such parts
    comes back unchanged."""
    if not any(ch in text for ch in "[【(（♪♫#"):
        return text
    out = _SQUARE.sub(" ", text)
    while True:  # innermost first: "([SIGHS])", "((laughs))"; a kept aside is hidden from the next round
        nxt = _PAREN.sub(lambda m: " " if _is_sound_aside(m.group(1)) else m.group(0).translate(_HIDE), out)
        if nxt == out:
            break
        out = nxt
    out = out.translate(_SHOW)
    out = unsung(out)
    if out == text:
        return text
    while True:  # italics left empty, nested too: "<i><b>[sighs]</b></i>"
        nxt = _EMPTY_TAG.sub(" ", out)
        if nxt == out:
            break
        out = nxt
    out = " ".join(out.split())
    out = re.sub(r"\s+([,.!?;:…»”)）])", r"\1", out)  # "Hello [LAUGHS] ." -> "Hello."
    out = re.sub(r"([(（])\s+", r"\1", out)  # "(I think (laughs))" -> "(I think)"
    out = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", out)  # "He was, (laughs), here." -> "He was, here."
    out = re.sub(r"[,;:]+(?=[.!?…])", "", out)  # "Hello, (laughs)." -> "Hello."
    out = re.sub(r"^(?:[-–—]\s*)?[,;:]\s*", "", out)  # a comma or colon the cue left in front
    out = re.sub(r"^(?:[-–—]\s*)+(?=[-–—]\s)", "", out)  # "- - No!": the first speaker said nothing
    out = re.sub(r"\s+[-–—]\s*$", "", out)  # "Yes. -": the second speaker said nothing
    out = re.sub(r"^([-–—])\s*$", "", out)  # only a dialogue dash left
    bare = _TAGS.sub("", out)
    if not _SPOKEN.search(bare) or _BARE_LABEL.match(bare):
        return ""
    return out.strip()


def is_sdh_text(text: str) -> bool:
    """A subtitle line with nothing to say aloud: music ("♪ ... ♪", "# ... #", a line opening or closing with a note),
    square / CJK bracket blocks only ("[DINGS]", "[CRASHING] [MAN GASPING]", "【拍手】", "[JEFF]": in subtitles such a
    block is always a sound description, a stage cue or a caption tag), parenthesized sound / action cues only
    ("(applause)", "(<i> camera whirs</i> )", "(DOG BARKING)", "（笑い声）"), also nested, punctuated, after a speaker
    label or for two speakers ("([SIGHS])", "(laughs).", "Jeff: (laughs)", "- [SIGHS] - [COUGHS]"). A parenthesized
    thought ("(I have to find him.)") and a line with words besides the description ("(laughs) That was close") are
    dialogue. Exactly the lines ``strip_non_speech_annotations`` leaves empty."""
    return bool(text.strip()) and not strip_non_speech_annotations(text)


def is_non_speech(text: str) -> bool:
    """A subtitle line that only describes a sound or a stage cue (``is_sdh_text``): "[laughter]", "(applause)",
    "(LAUGHS)", "[DOOMSDAY ROARS]", "[ГРОХОТ]", "♪ ... ♪". A line with words besides the description
    ("(laughs) That was close") is dialogue; ``strip_non_speech_annotations`` keeps only its words."""
    return is_sdh_text(text)


def mark_non_speech(records: Iterable[dict[str, Any]], key: str = "text_en") -> int:
    """Set ``non_speech: true`` on the records whose text is a sound description; returns how many."""
    count = 0
    for record in records:
        if record.get("non_speech") or is_non_speech(_text(record, key)):
            record["non_speech"] = True
            count += 1
    return count


def chapter_op_ed(chapters: Sequence[dict[str, Any]]) -> list[tuple[float, float]]:
    """Opening / ending intervals (seconds) from the video's chapters (``title``, ``start``, ``end``; as ffprobe or
    ``source.json`` gives them): the chapters titled OP, ED, Opening, Ending, Intro, Outro, Credits."""
    found = []
    for chapter in chapters:
        title = str(chapter.get("title") or (chapter.get("tags") or {}).get("title") or "").strip()
        try:
            start = float(chapter.get("start_time", chapter.get("start")))
            end = float(chapter.get("end_time", chapter.get("end")))
        except (TypeError, ValueError):
            continue
        if title and _OP_ED_TITLE.match(title) and end > start:
            found.append((start, end))
    return found


def marker_op_ed(records: Sequence[dict[str, Any]], key: str = "text_en") -> list[tuple[float, float]]:
    """Intervals (seconds) of the lines marked as the opening / ending in the subtitles ("[OP]", "(Ending)") or by an
    ``op_ed`` field; a song's lyrics right after such a mark are inside its interval only when marked too."""
    return [(r["start"] / 1000, r["end"] / 1000) for r in records
            if r.get("op_ed") or _OP_ED_MARK.match(_text(r, key))]


def op_ed_intervals(policy: Any, records: Sequence[dict[str, Any]] = (),
                    chapters: Sequence[dict[str, Any]] = ()) -> list[tuple[float, float]]:
    """Merged opening / ending intervals of an episode (seconds on the media timeline) under ``policy``
    (``stt.shows.OpEdPolicy``): explicit intervals, chapters (when ``policy.chapters``) and subtitle markers
    (when ``policy.markers``). Empty when the policy is off."""
    if not policy.enabled:
        return []
    spans = list(policy.intervals)
    if policy.chapters:
        spans += chapter_op_ed(chapters)
    if policy.markers:
        spans += marker_op_ed(records)
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def in_intervals(start_ms: float, end_ms: float, intervals: Sequence[tuple[float, float]], share: float = 0.5) -> bool:
    """Whether at least ``share`` of a line (milliseconds) lies inside the intervals (seconds)."""
    start, end = start_ms / 1000, end_ms / 1000
    inside = sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)
    return inside > 0 and inside / max(end - start, 1e-3) >= share


def media_chapters(media: Any, timeout_s: float = 60.0) -> list[dict[str, Any]]:
    """The video's chapters (``title``, ``start``, ``end`` in seconds) read by ffprobe (next to ffmpeg); none when the
    video has no chapters or ffprobe is missing."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from utils.ffmpeg import ffmpeg_exe

    try:
        sibling = Path(ffmpeg_exe()).with_name("ffprobe")
        probe = str(sibling) if sibling.exists() else shutil.which("ffprobe")
        if not probe:
            return []
        report = subprocess.run([probe, "-v", "error", "-print_format", "json", "-show_chapters", str(media)],
                                capture_output=True, text=True, timeout=timeout_s)
        chapters = json.loads(report.stdout or "{}").get("chapters") or []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [{"title": (c.get("tags") or {}).get("title", ""), "start": c.get("start_time"), "end": c.get("end_time")}
            for c in chapters]
