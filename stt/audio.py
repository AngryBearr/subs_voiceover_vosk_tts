"""Media decoding helpers (PyAV-based, no system ffmpeg required)."""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000

log = logging.getLogger(__name__)

# ISO 639-2/B, 639-2/T and a few English names -> ISO 639-1 (the code ``show.source_lang`` uses)
_LANG_ALIASES: dict[str, str] = {
    "eng": "en", "english": "en",
    "jpn": "ja", "japanese": "ja",
    "rus": "ru", "russian": "ru",
    "deu": "de", "ger": "de", "german": "de",
    "fra": "fr", "fre": "fr", "french": "fr",
    "spa": "es", "spanish": "es",
    "zho": "zh", "chi": "zh", "chinese": "zh",
    "kor": "ko", "korean": "ko",
    "ita": "it", "italian": "it",
    "por": "pt", "portuguese": "pt",
    "ukr": "uk", "ukrainian": "uk",
    "pol": "pl", "polish": "pl",
    "tur": "tr", "turkish": "tr",
    "dut": "nl", "nld": "nl", "dutch": "nl",
    "swe": "sv", "swedish": "sv",
    "fin": "fi", "finnish": "fi",
    "cze": "cs", "ces": "cs", "czech": "cs",
    "heb": "he", "hebrew": "he",
    "ara": "ar", "arabic": "ar",
    "hin": "hi", "hindi": "hi",
    "nor": "no", "nob": "no", "nno": "no", "nb": "no", "nn": "no", "norwegian": "no",
    "dan": "da", "danish": "da",
    "hun": "hu", "hungarian": "hu",
    "ron": "ro", "rum": "ro", "romanian": "ro",
    "ell": "el", "gre": "el", "greek": "el",
    "tha": "th", "thai": "th",
    "vie": "vi", "vietnamese": "vi",
    "ind": "id", "indonesian": "id",
    "slk": "sk", "slo": "sk", "slovak": "sk",
    "bul": "bg", "bulgarian": "bg",
    "hrv": "hr", "croatian": "hr",
    "srp": "sr", "serbian": "sr",
    "cat": "ca", "catalan": "ca",
    "per": "fa", "fas": "fa", "persian": "fa",
}
_UNKNOWN_LANGS = frozenset({"", "und", "unk", "mis", "mul", "zxx", "xx"})
# Tracks that are not the main programme in that language: commentary, audio description. A bare "director" is not
# one: "Director's Cut 5.1" is the film itself.
_ACCESSORY_WORDS = ("commentary", "комментар", "director's comment", "director’s comment", "directors comment",
                    "director comment", "descriptive", "audio description", "visually impaired", "тифлокомментар")
_ORIGINAL_WORDS = ("original", "оригинал")
# no speech to recognize or a different programme: commentary, description, music and effects only, karaoke
_ACCESSORY_FLAGS = ("comment", "visual_impaired", "hearing_impaired", "descriptions", "clean_effects", "karaoke")
# A dub named only in the title (no ``dub`` disposition): English words as whole words ("Dublin" is not one), Russian
# stems as they are (дубляж, дублированный, многоголосый / одноголосый / закадровый перевод)
_DUB_TITLE = re.compile(r"\b(?:dub|dubbed|dubbing|voice[- ]?over)\b|дубляж|дублирован|многоголос|одноголос|закадров",
                        re.IGNORECASE)

_REPORTED_MAX = 512  # decisions remembered (a long-running UI opens many videos)
# (resolved media, its mtime_ns and size, language) whose choice was already logged, oldest first
_REPORTED: OrderedDict[tuple[str, int, int, str], None] = OrderedDict()
_REPORTED_GUARD = threading.Lock()


def normalize_lang(code: str | None) -> str:
    """ISO 639-1 code of a language tag: ``"eng"``, ``"en-US"``, ``"en_GB"`` -> ``"en"``; ``"ger"``/``"deu"`` ->
    ``"de"``. Unknown or undetermined tags (``None``, ``"und"``, ``"unk"``) give ``""``; codes without an alias are
    returned lower case as they are."""
    if code is None:
        return ""
    primary = str(code).strip().lower().replace("_", "-").split("-")[0]
    if primary in _UNKNOWN_LANGS:
        return ""
    return _LANG_ALIASES.get(primary, primary)


@dataclass(frozen=True)
class AudioStreamInfo:
    """One audio stream of a media file; ``position`` is its index among the audio streams (``0:a:<position>``)."""

    position: int
    language: str  # normalized (``normalize_lang``), "" when untagged
    raw_language: str
    title: str
    channels: int
    default: bool
    original: bool
    dub: bool
    accessory: bool  # commentary, audio description, hearing/visually impaired

    def describe(self) -> str:
        return (f"a:{self.position} language={self.raw_language or '-'} title={self.title or '-'} "
                f"channels={self.channels}{' default' if self.default else ''}")


def _flag(disposition: Any, name: str) -> bool:
    try:
        return bool(disposition & getattr(type(disposition), name))
    except (AttributeError, TypeError):
        return False


def audio_streams(container: Any) -> list[AudioStreamInfo]:
    """The audio streams of an open PyAV container, in order."""
    found: list[AudioStreamInfo] = []
    for position, stream in enumerate(container.streams.audio):
        meta = {str(k).lower(): str(v) for k, v in (stream.metadata or {}).items()}
        raw = meta.get("language", "")
        title = meta.get("title", "")
        lowered = title.lower()
        disposition = getattr(stream, "disposition", None)
        try:
            channels = int(stream.codec_context.channels or 0)
        except (AttributeError, TypeError, ValueError):
            channels = 0
        accessory = (any(_flag(disposition, f) for f in _ACCESSORY_FLAGS)
                     or any(word in lowered for word in _ACCESSORY_WORDS))
        found.append(AudioStreamInfo(
            position=position, language=normalize_lang(raw), raw_language=raw, title=title, channels=channels,
            default=_flag(disposition, "default"),
            original=_flag(disposition, "original") or any(word in lowered for word in _ORIGINAL_WORDS),
            dub=_flag(disposition, "dub") or bool(_DUB_TITLE.search(title)), accessory=accessory))
    return found


def _report_once(container: Any, language: str, level: int, message: str, *args: Any) -> None:
    """Log a stream choice once per video file and language: the same file named another way is one file, a file
    replaced since (another time or size) is a new one; only the last ``_REPORTED_MAX`` are remembered."""
    name = str(getattr(container, "name", ""))
    path, mtime_ns, size = name, 0, 0
    try:
        resolved = Path(name).resolve()
        stat = resolved.stat()
        path, mtime_ns, size = str(resolved), stat.st_mtime_ns, stat.st_size
    except (OSError, RuntimeError, ValueError):
        pass
    key = (path, mtime_ns, size, language)
    with _REPORTED_GUARD:
        if key in _REPORTED:
            _REPORTED.move_to_end(key)
            return
        _REPORTED[key] = None
        while len(_REPORTED) > _REPORTED_MAX:
            _REPORTED.popitem(last=False)
    log.log(level, message, *args)


def select_audio_stream(container: Any, language: str | None = None) -> int:
    """Index among the audio streams (``0:a:<index>``) of the track in ``language`` (``show.source_lang``).

    No ``language`` or a single audio stream: 0, as before. Otherwise the streams tagged with that language win;
    among several, the main programme beats commentary and audio description, an original track beats a dub, then the
    default track, more channels and the earlier stream. When no stream is tagged with the language, stream 0 is kept
    and a warning lists the streams."""
    streams = audio_streams(container)
    wanted = normalize_lang(language)
    if not wanted or len(streams) <= 1:
        return 0
    matches = [s for s in streams if s.language == wanted]
    name = Path(str(getattr(container, "name", ""))).name
    if not matches:
        listing = "; ".join(s.describe() for s in streams)
        untagged = [s for s in streams if not s.language]
        why = ("some audio streams carry no language tag, so the right one cannot be told"
               if untagged else f"no audio stream is tagged {wanted!r}")
        _report_once(container, wanted, logging.WARNING,
                     "%s: %s; keeping the first audio stream (a:0). Streams: %s", name, why, listing)
        return 0
    best = min(matches, key=lambda s: (s.accessory, not s.original, s.dub, not s.default, -s.channels, s.position))
    if best.position != 0:
        _report_once(container, wanted, logging.INFO, "%s: audio stream for %r is %s (instead of a:0)", name,
                     wanted, best.describe())
    return best.position


def audio_stream_index(path: str | Path, language: str | None = None) -> int:
    """``select_audio_stream`` of a media file (0 without ``language``, without opening the file)."""
    if not normalize_lang(language):
        return 0
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Media not found: {path}")
    with av.open(str(path)) as container:
        return select_audio_stream(container, language)


def load_audio(
    path: str | Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    language: str | None = None,
    stream: int | None = None,
) -> np.ndarray:
    """Decode an audio stream of a media file to float32 (mono, or stereo with `channels=2`).

    The stream is the first one, or with ``language`` the one ``select_audio_stream`` picks for it (a film with a
    Russian dub first and the English original second gives the original for ``language="en"``); ``stream`` (an
    index among the audio streams, e.g. ``source.json["audio_stream"]``) names it directly and wins over ``language``.

    `start` and `duration` (seconds) select an interval on the media presentation
    timeline, i.e. the same timeline subtitles use. Returned length is exact; stereo
    audio has shape (samples, 2).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Media not found: {path}")
    if start < 0 or (duration is not None and duration <= 0):
        raise ValueError("start must be >= 0 and duration must be > 0")

    first = int(round(start * sample_rate))
    last = None if duration is None else first + int(round(duration * sample_rate))
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    resampler = av.AudioResampler(format="flt", layout="mono" if channels == 1 else "stereo", rate=sample_rate)
    pieces: list[np.ndarray] = []
    origin: int | None = None  # target-rate sample index of the first decoded sample
    decoded = 0

    with av.open(str(path)) as container:
        streams = container.streams.audio
        if not streams:
            raise ValueError(f"No audio stream in {path}")
        if stream is not None and not 0 <= stream < len(streams):
            raise ValueError(f"{path} has no audio stream a:{stream} ({len(streams)} audio streams)")
        source = streams[stream if stream is not None else select_audio_stream(container, language)]
        if start > 0:
            container.seek(int(start / source.time_base), stream=source, backward=True)
        for frame in container.decode(source):
            if origin is None:
                origin = int(round((frame.time or 0.0) * sample_rate))
            for out in resampler.resample(frame):
                data = out.to_ndarray().reshape(-1, channels)
                pieces.append(data)
                decoded += len(data)
            if last is not None and origin + decoded >= last:
                break
        for out in resampler.resample(None):
            pieces.append(out.to_ndarray().reshape(-1, channels))

    if pieces:
        audio = np.concatenate(pieces).astype(np.float32, copy=False)
    else:
        audio = np.zeros((0, channels), np.float32)
    origin = origin or 0
    if origin > first:
        # Stream starts after the requested position: pad with silence.
        audio = np.concatenate([np.zeros((origin - first, channels), np.float32), audio])
        origin = first
    audio = audio[first - origin :]
    if last is not None:
        wanted = last - first
        if len(audio) < wanted:
            log.warning("Media ended %.2fs before the requested interval end", (wanted - len(audio)) / sample_rate)
        audio = audio[:wanted]
    return np.ascontiguousarray(audio[:, 0] if channels == 1 else audio)


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono float audio as 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), sample_rate, subtype="PCM_16")


def read_wav(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a mono WAV written by `save_wav` (sample rate must match)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, got {sr} Hz")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)
