"""Gender of the lines of speakers whose gender stayed unknown, from the lines' own voices.

The voice estimate abstains on little clean speech and the naming LLM may find no evidence, so some
speakers stay "unknown" (voiced as male, translated in the masculine). Each of their lines of 1.2+ s
is classified by the same age/gender model (audeering) and keeps its own confident gender (p >= 0.9):
such speakers are mostly mixed clusters ("camp voices", "challenge voices"); a speaker whose confident
lines mostly agree (3+ lines, 70%) also gets that gender, for its short and unclear lines. Runs after the naming, before the translation, so both the voice and the Russian
grammar follow it. On the S10 SDH-labelled lines (E01/E12/E16, 243 lines) the right gender went from
78.2% to 84.4%; on S29E01/E05-E08 it touched 6 of 2756 lines (there are few unknown speakers).
Trusting the line's voice for speakers of known gender did not pay with audeering alone: it is often the
one that is wrong (shouting men at challenges heard as women; 37 fixed, 36 broken on S51).

The override for speakers of KNOWN gender (the gender only, never the speaker) averages audeering with a
logistic regression on a ResNet293 voice print of the whole line and acts only when the average is sure of the
OTHER gender (p_female >= 0.9 for a male speaker, <= 0.1 for a female one; ``line_gender.voice_override``). The
classifier and its own voice-print weights (a fine-tune on audited data, not the speaker model of the pipeline) are
downloaded from Hugging Face (``GENDER_REPO``, pinned; ``scripts/install.sh`` fetches them); offline without them the
older local pair (``models/gender/resnet293-ft-gender.npz`` on ``models/speaker/resnet293-ft``) is used. On 899 voiced
S51 contestant lines it changed 33: 31 fixed, 2 broken (86.2% -> 89.4% right gender; the older pair: 26, 22 fixed,
4 broken, 88.2%). The host is skipped; every
changed cue gets ``"gender_by_voice": {"p_female", "speaker_gender"}`` and is listed by ``stt.review`` for a
person; ``corrections.json`` ``{"gender": ...}`` wins over it (``stt.dub``).

Distorted lines (M6C-2): with an ``acoustic.json`` (``stt.acoustic``) next to the subtitles, a line heard through a
radio / TV, shouted or cried, or spoken in a strongly echoing hall (``cue_distortion_flags``) is not trusted as much:
the override never changes such a line of a known speaker by itself (it is kept as a hint for ``stt.review`` in
``line_gender.voice_override.distorted_hints``), and in the vote of an unknown speaker it weighs
``DISTORTED_VOTE_WEIGHT`` instead of 1. Without ``acoustic.json`` everything works as before. ``--calibrate`` (off by
default, not measured yet) additionally pulls p(female) of short and distorted lines towards 0.5
(``calibrate_p_female``).

The own-voice guard (R1) cancels a known-card flip when the line is closest to its own speaker's
clean-line centroid and that speaker's clean scored lines mostly agree with the card. It uses the
audit's original ``resnet293-ft`` prints, not the gender classifier's fine-tuned print space. Cancelled
lines keep their card gender before translation and are saved as ``voice_override.own_voice_hints``.

    subs_env/bin/python -m stt.line_gender <episode folder> [--device cuda] [--voice-override 0.9] [--skip-speakers S01,S02]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
import sys
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from stt.runner import load_json, save_json

log = logging.getLogger("stt.line_gender")

MIN_MS = 1200  # shorter lines carry too little voice
MAX_MS = 8000  # longer lines are classified on their first 8 s
CONFIDENT = 0.9  # p(female) >= CONFIDENT is female, <= 1 - CONFIDENT male
VOTE_LINES, VOTE_SHARE = 3, 0.7  # a speaker's gender from its lines: at least this many, this share agreeing
OVERRIDE_P = 0.9  # speakers of known gender: the averaged p must be this sure of the other gender
OVERRIDE_MIN_MS = 500  # shorter lines carry too little voice
DISTORTED_TAGS = ("band_limited_radio", "scream_cry")  # stt.acoustic tags that distort the voice when active
STRONG_REVERB_SCORE = 0.70  # reverb_proxy counts only from this score: a strongly echoing hall, not a light reverb
DISTORTED_VOTE_WEIGHT = 0.35  # weight of a distorted line in the gender vote of an unknown speaker (a clean one: 1)
DISTORTED_UNKNOWN_LINE_P = 0.95  # a distorted line of a speaker left unknown keeps its own gender only this sure
OWN_GUARD_MIN_COS = 0.25
OWN_GUARD_MARGIN = 0.05
SPEAKER_AGREE_SHARE = 0.75
SPEAKER_MIN_LINES = 5
CENTROID_LINES = 24
CENTROID_MIN_LINES = 3
MODELS = Path(__file__).resolve().parents[1] / "models"
CLASSIFIER = MODELS / "gender" / "resnet293-ft-gender.npz"  # the older local pair, used when the download fails
VOICE_WEIGHTS = MODELS / "speaker" / "resnet293-ft" / "avg_model.pt"
GENDER_REPO = "AngryBear9019/survivor-gender-resnet293"  # gender.npz + the avg_model.pt its prints come from
GENDER_REVISION = "2634450d433785c26fc03ecc0a1bb09cf10679dd"


def runtime_classifier() -> Path:
    """Optional classifier paired with the process-local speaker checkpoint."""
    return Path(os.environ.get("STT_GENDER_CLASSIFIER", str(CLASSIFIER))).expanduser().resolve(strict=True)


def gender_files() -> tuple[Path, Path]:
    """The classifier and the voice-print weights it was trained on.

    ``STT_GENDER_CLASSIFIER`` (experiments) pairs a classifier with ``STT_SPEAKER_CHECKPOINT``; otherwise the
    published pair is downloaded (cached by huggingface_hub), and the older local pair is the offline fallback."""
    from stt.refine_speakers import runtime_checkpoint

    if os.environ.get("STT_GENDER_CLASSIFIER"):
        return runtime_classifier(), runtime_checkpoint() or VOICE_WEIGHTS
    try:
        from huggingface_hub import hf_hub_download

        return (Path(hf_hub_download(GENDER_REPO, "gender.npz", revision=GENDER_REVISION)),
                Path(hf_hub_download(GENDER_REPO, "avg_model.pt", revision=GENDER_REVISION)))
    except Exception as exc:  # offline, hub down
        if runtime_checkpoint() is not None:  # the local pair's prints would come from that checkpoint
            raise ValueError("STT_SPEAKER_CHECKPOINT requires a paired STT_GENDER_CLASSIFIER for line gender") from exc
        log.warning("gender classifier %s not available (%s); using the local %s", GENDER_REPO, exc, CLASSIFIER)
        return CLASSIFIER, VOICE_WEIGHTS


def heard(p_female: float) -> str | None:
    return "female" if p_female >= CONFIDENT else "male" if p_female <= 1 - CONFIDENT else None


def _tag_ok(profile: Mapping[str, Any], name: str) -> tuple[bool, float]:
    """(active with a trusted measurement, score) of one tag of a saved ``AcousticProfile``."""
    tags = profile.get("tags")
    tag = tags.get(name) if isinstance(tags, Mapping) else None
    if not isinstance(tag, Mapping) or not tag.get("active") or tag.get("status") != "ok":
        return False, 0.0
    try:
        score = float(tag.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    return True, score if math.isfinite(score) else 0.0


def cue_distortion_flags(acoustic_data: Mapping[str, Any] | None, cue: Mapping[str, Any], pos: int = 0) -> list[str]:
    """Active distorting tags of a cue in a loaded ``acoustic.json``: radio / TV voice, shout or cry, strong echo.

    Profiles are keyed as ``stt.acoustic.analyze_cues`` writes them: by the cue's ``index`` (``5.0`` -> ``"5"``),
    by the position ``pos`` only when the cue has no ``index``. Only tags measured with ``status == "ok"`` count,
    ``reverb_proxy`` only from ``STRONG_REVERB_SCORE``. No data, no profile -> ``[]`` (the cue is treated as clean)."""
    if not acoustic_data:
        return []
    profiles = acoustic_data.get("cues")
    if not isinstance(profiles, Mapping):
        return []
    key = cue["index"] if "index" in cue else pos
    profile = profiles.get(str(key))
    if profile is None and not isinstance(key, bool):
        try:
            norm_key = int(key)
        except (TypeError, ValueError, OverflowError):
            norm_key = None
        if norm_key is not None and norm_key == key and str(norm_key) != str(key):
            profile = profiles.get(str(norm_key))
    if not isinstance(profile, Mapping):
        return []
    flags = [name for name in DISTORTED_TAGS if _tag_ok(profile, name)[0]]
    reverb, score = _tag_ok(profile, "reverb_proxy")
    if reverb and score >= STRONG_REVERB_SCORE:
        flags.append("reverb_proxy")
    return flags


def calibrate_p_female(p_female: float, duration_ms: int, *, acoustic_flags: Sequence[str] = (),
                       short_ms: int = 1200, min_ms: int = OVERRIDE_MIN_MS) -> float:
    """``p_female`` pulled towards 0.5 for short and distorted lines (temperature scaling of its logit).

    The temperature is 1 for a clean line of ``short_ms`` or longer (the value is returned unchanged), grows by up to
    0.5 as the line shortens to ``min_ms`` and by 0.45 per distorting tag (at most two count). Monotonic in
    ``p_female``; 0.5 stays 0.5. A value that is not a finite number (``NaN``, ``inf``) says nothing: 0.5."""
    if not math.isfinite(p_female):
        return 0.5
    p = min(max(float(p_female), 1e-5), 1.0 - 1e-5)
    temperature = 1.0
    if duration_ms < short_ms:
        temperature += 0.5 * max(0.0, (short_ms - max(duration_ms, min_ms)) / max(1, short_ms - min_ms))
    if acoustic_flags:
        temperature += 0.45 * min(len(acoustic_flags), 2)
    if temperature == 1.0:
        return p
    return 1.0 / (1.0 + math.exp(-math.log(p / (1.0 - p)) / temperature))


def decide(cues: list[dict[str, Any]], speakers: list[dict[str, Any]], p_female: dict[int, float], *,
           acoustic_data: Mapping[str, Any] | None = None, distorted_weight: float = DISTORTED_VOTE_WEIGHT,
           ) -> tuple[dict[str, str], dict[int, str]]:
    """({speaker id: gender} voted from the lines, {cue index: gender} for lines of still-unknown speakers).

    With ``acoustic_data`` (a loaded ``acoustic.json``) a distorted line (``cue_distortion_flags``) votes with
    ``distorted_weight`` instead of 1, never goes against the gender its speaker was voted, and for a speaker left
    unknown keeps its own gender only from ``DISTORTED_UNKNOWN_LINE_P``. A speaker gets a gender only when at least
    one clean line voted for it: radio or shouted lines alone, however many, never fill the speaker card. Without
    ``acoustic_data`` every line is clean and nothing changes."""
    unknown = {s["id"] for s in speakers if s.get("gender") not in ("male", "female")}
    votes: dict[str, Counter] = defaultdict(Counter)
    clean_votes: dict[str, Counter] = defaultdict(Counter)  # lines without distortion, per gender
    confident: list[tuple[dict[str, Any], str, bool]] = []  # (cue, heard gender, distorted)
    for pos, cue in enumerate(cues):
        g = heard(p_female[cue["index"]]) if cue["index"] in p_female else None
        if cue.get("speaker") in unknown and g:
            distorted = bool(cue_distortion_flags(acoustic_data, cue, pos))
            votes[cue["speaker"]][g] += distorted_weight if distorted else 1
            if not distorted:
                clean_votes[cue["speaker"]][g] += 1
            confident.append((cue, g, distorted))
    voted = {}
    for sid, counts in votes.items():
        g, n = counts.most_common(1)[0]
        total = sum(counts.values())
        # 1e-9: weighted votes are floats (7 * 0.35 / 3.5 must count as the 70% it is)
        if n >= VOTE_LINES - 1e-9 and n / total >= VOTE_SHARE - 1e-9 and clean_votes[sid][g] >= 1:
            voted[sid] = g
    lines: dict[int, str] = {}  # a confident line keeps its own voice: these clusters often mix people
    for cue, g, distorted in confident:
        if distorted:
            sid = cue["speaker"]
            if sid in voted:
                if g != voted[sid]:  # the clean vote of the speaker is more reliable than a distorted line
                    continue
            else:
                p = p_female[cue["index"]]
                if not (p >= DISTORTED_UNKNOWN_LINE_P - 1e-9 or p <= 1 - DISTORTED_UNKNOWN_LINE_P + 1e-9):
                    continue
        lines[cue["index"]] = g
    return voted, lines


def apply(cues: list[dict[str, Any]], speakers: list[dict[str, Any]], voted: dict[str, str],
          lines: dict[int, str]) -> int:
    """Write the decisions into the speaker cards and the cues; returns the number of cues changed."""
    for speaker in speakers:
        if speaker["id"] in voted:
            speaker.update(gender=voted[speaker["id"]], gender_source="line vote")
    changed = 0
    for cue in cues:
        gender = lines.get(cue["index"]) or voted.get(cue.get("speaker") or "")
        if gender and cue.get("gender") != gender:
            cue["gender"] = gender
            changed += 1
    return changed


def voice_prints(model: Any, clips: list[np.ndarray], *, max_s: float = 6.0, bucket_s: float = 0.25, min_s: float = 0.5,
                 batch: int = 64, device: str = "cuda", rate: int = 16000) -> np.ndarray:
    """Unit resnet293-ft prints of whole lines: centre crop to ``max_s``, length bucketed down to ``bucket_s``
    (so lines batch), at least ``min_s``. ``model`` is ``WespeakerTorch(...).model``. Shared with the training script."""
    import torch

    out = np.zeros((len(clips), 256), dtype=np.float32)
    buckets: dict[int, list[int]] = defaultdict(list)
    lo, hi = round(min_s / bucket_s), int(max_s / bucket_s)
    for i, clip in enumerate(clips):
        buckets[max(lo, min(int(len(clip) / rate / bucket_s), hi))].append(i)
    with torch.no_grad():
        for b, idx in buckets.items():
            n = int(b * bucket_s * rate)
            for k in range(0, len(idx), batch):
                part = idx[k:k + batch]
                x = np.stack([crop(clips[i], n) for i in part]).astype(np.float32)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    out[part] = model(torch.from_numpy(x).to(device)[:, None]).float().cpu().numpy()
    return out / (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-9)


def crop(clip: np.ndarray, n: int) -> np.ndarray:
    """Centre crop to ``n`` samples (zero-padded at the end when shorter)."""
    if len(clip) >= n:
        start = (len(clip) - n) // 2
        return clip[start:start + n]
    return np.pad(clip, (0, n - len(clip)))


_MONOLOGUE_GAP_MS = 2500  # consecutive lines of one speaker closer than this belong to one monologue
_CONT_GAP_MS = 800  # continuation of an unfinished sentence by the same speaker
_SENTENCE_END_CHARS = (".", "?", "!", "…", "。", "？", "！")


def _ends_sentence_text(cue: dict[str, Any]) -> bool:
    raw = " ".join(str(t) for t in (cue.get("text") or [])).strip().rstrip('"\')»」』')
    return bool(raw) and raw.endswith(_SENTENCE_END_CHARS)


def _starts_continuation(cue: dict[str, Any]) -> bool:
    """True when the cue text begins mid-sentence (lowercase letter or CJK continuation)."""
    raw = " ".join(str(t) for t in (cue.get("text") or [])).strip().lstrip('"\'«(—–- ')
    if not raw:
        return False
    ch = raw[0]
    return ch.islower() or "\u3040" <= ch <= "\u9fff"


def _gap_ms(prev_cue: dict[str, Any], cur_cue: dict[str, Any]) -> int | None:
    """Gap in ms between two cues, or None when either cue lacks ``start``/``end`` timestamps."""
    p_end, c_start = prev_cue.get("end"), cur_cue.get("start")
    if p_end is None or c_start is None:
        return None
    return int(c_start) - int(p_end)


def _duration_ms(cue: Mapping[str, Any]) -> int:
    """Length of a cue in ms from ``duration``, else ``end - start``; 0 when neither is usable."""
    try:
        if cue.get("duration") is not None:
            return int(cue["duration"])
        return int(cue["end"]) - int(cue["start"])
    except (KeyError, TypeError, ValueError):
        return 0


def raw_flips(cues: Sequence[Mapping[str, Any]], speakers: Sequence[Mapping[str, Any]],
              p_female: Mapping[int, float], threshold: float = OVERRIDE_P,
              skip_speakers: Collection[str] = frozenset(), *,
              acoustic_data: Mapping[str, Any] | None = None, calibrate: bool = False,
              ) -> dict[int, tuple[str, float]]:
    """Known-card override candidates, before distortion, own-voice and monologue guards; no mutations."""
    known = {s["id"]: s["gender"] for s in speakers
             if s.get("gender") in ("male", "female") and s.get("gender_source") != "manual"}
    out: dict[int, tuple[str, float]] = {}
    for pos, cue in enumerate(cues):
        sid = cue.get("speaker")
        p = p_female.get(cue["index"])
        if sid not in known or p is None or not math.isfinite(p) or sid in skip_speakers or cue.get("ocr"):
            continue
        if calibrate:
            p = calibrate_p_female(p, _duration_ms(cue),
                                   acoustic_flags=cue_distortion_flags(acoustic_data, cue, pos))
        gender = "female" if p >= threshold - 1e-9 else "male" if p <= 1 - threshold + 1e-9 else None
        if gender and gender != known[sid]:
            out[cue["index"]] = (gender, p)
    return out


def own_voice_guard(cues: Sequence[dict[str, Any]], speakers: Sequence[Mapping[str, Any]],
                    p_female: Mapping[int, float], raw: Mapping[int, tuple[str, float]],
                    prints: Mapping[int, np.ndarray], acoustic_data: Mapping[str, Any] | None = None,
                    ) -> dict[int, dict[str, Any]]:
    """Candidates clearly closest to their own, mostly card-agreeing speaker; no input is changed.

    Centroids exclude flip candidates (``raw``) so misattributed lines do not pollute the speaker vector, while
    card-agreement share counts *every* clean scored line of the speaker (including ``raw``) so a wrong-card
    speaker cannot look unanimously agreeing by dropping all its strong disagreements. When an episode has no
    opposite-gender centroid to compare against, the guard abstains."""
    from stt.own_voice import is_plain_cue
    from stt.voice_audit import _cos, _unit, person_key

    by_id = {s["id"]: s for s in speakers}
    known = {s["id"]: s["gender"] for s in speakers if s.get("gender") in ("male", "female")}
    person_keys = {sid: person_key(sid, by_id[sid]) for sid in known}
    scored_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    centroid_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pos, cue in enumerate(cues):
        idx, sid = cue["index"], cue.get("speaker")
        if sid in known and idx in p_female and math.isfinite(p_female[idx]) \
                and _duration_ms(cue) >= OVERRIDE_MIN_MS and is_plain_cue(cue) and not cue.get("on_screen") \
                and " ".join(cue.get("text") or []).strip() and not cue_distortion_flags(acoustic_data, cue, pos):
            scored_clean[sid].append(cue)
            if idx not in raw:
                centroid_clean[sid].append(cue)
    centroids: dict[str, np.ndarray] = {}
    for sid, lines in centroid_clean.items():
        vectors = [unit for cue in sorted(lines, key=lambda c: -_duration_ms(c))
                   if cue["index"] in prints and (unit := _unit(prints[cue["index"]])) is not None][:CENTROID_LINES]
        if len(vectors) >= CENTROID_MIN_LINES and all(v.shape == vectors[0].shape for v in vectors):
            centroid = _unit(np.mean(np.stack(vectors), axis=0))
            if centroid is not None:
                centroids[sid] = centroid
    out: dict[int, dict[str, Any]] = {}
    for cue in cues:
        idx, sid = cue["index"], cue.get("speaker")
        if idx not in raw or idx not in prints or sid not in centroids:
            continue
        vector = _unit(prints[idx])
        sims = {other: cos for other, centroid in centroids.items() if (cos := _cos(vector, centroid)) is not None}
        own = sims.get(sid)
        if own is None:
            continue
        lines = scored_clean[sid]
        if len(lines) < SPEAKER_MIN_LINES:
            continue
        agree = sum((p_female[c["index"]] >= 0.5) == (known[sid] == "female") for c in lines) / len(lines)
        opposite = {other: cos for other, cos in sims.items() if known[other] != known[sid]}
        if not opposite:  # no opposite-gender centroid to compare against: abstain rather than blanket-cancel
            continue
        best = max(opposite, key=lambda other: opposite[other])
        best_cos = opposite[best]
        # Split clusters of the same person are allies, not competitors for rank #1.
        other_people = [cos for other, cos in sims.items() if person_keys[other] != person_keys[sid]]
        best_other_person = max(other_people) if other_people else own
        if own >= best_other_person - 1e-9 and own >= OWN_GUARD_MIN_COS - 1e-9 \
                and own - best_cos >= OWN_GUARD_MARGIN - 1e-9 \
                and agree >= SPEAKER_AGREE_SHARE:
            out[idx] = {"index": idx, "speaker": sid, "speaker_gender": known[sid],
                        "heard_gender": raw[idx][0], "p_female": raw[idx][1], "own_cos": own,
                        "best_new_cos": best_cos, "best_new_speaker": best,
                        "best_card_gender_cos": max(cos for other, cos in sims.items() if known[other] == known[sid]),
                        "agree_share": agree, "agree_n": len(lines)}
    return out


def override(cues: list[dict[str, Any]], speakers: list[dict[str, Any]], p_female: dict[int, float],
             threshold: float = OVERRIDE_P, skip_speakers: set[str] | frozenset[str] = frozenset(),
             *, smooth_monologue: bool = True,
             acoustic_data: Mapping[str, Any] | None = None,
             hints_out: list[dict[str, Any]] | None = None,
             calibrate: bool = False,
             line_prints: Mapping[int, np.ndarray] | None = None,
             own_hints_out: list[dict[str, Any]] | None = None,
             ) -> list[dict[str, Any]]:
    """Give a cue of a speaker of known gender the other gender when ``p_female`` is sure of it; returns the changes.

    Cues changed before are put back to their speaker's gender first, so a rerun decides afresh. Speakers of unknown
    gender (``decide`` handles them), manually gendered cards, ``skip_speakers`` (the host) and caption-only (ocr)
    cues keep their gender. With ``line_prints``, ``own_voice_guard`` cancels likely false flips before smoothing
    and appends them to ``own_hints_out``. Without prints, the legacy decisions are unchanged.
    With ``smooth_monologue`` (default), a single isolated gender flip sandwiched between two non-flipped lines of the
    same speaker (within ``_MONOLOGUE_GAP_MS``) or continuing an unfinished non-flipped sentence of the same speaker
    (within ``_CONT_GAP_MS``) is suppressed, preventing mid-monologue male/female jumps on loudspeakers, crying, or
    voice imitations. A flip blocked as distorted (below) changes nothing, so it does not count as a flipped
    neighbour of a clean flip: in ``[ok, clean flip, blocked, ok]`` the clean flip is still a single one and is
    smoothed. A blocked flip itself is judged against all flips, so two or more radio lines in a row keep their hints.

    With ``acoustic_data`` (a loaded ``acoustic.json``) a line that would be changed but is distorted
    (``cue_distortion_flags``: radio / TV, shout or cry, strong echo) keeps its speaker's gender and gets no
    ``gender_by_voice``; it is appended to ``hints_out`` (when given) as ``{"index", "speaker", "speaker_gender",
    "heard_gender", "p_female", "acoustic_flags"}`` for ``stt.review``. ``calibrate`` first passes every ``p_female``
    through ``calibrate_p_female`` (the cue's duration and flags). Without both, the result is the same as before.
    """
    known = {s["id"]: s["gender"] for s in speakers if s.get("gender") in ("male", "female")}
    for cue in cues:
        sid = cue.get("speaker")
        if sid not in known:
            continue
        if cue.pop("gender_by_voice", None):
            cue["gender"] = known[sid]
    raw = raw_flips(cues, speakers, p_female, threshold, skip_speakers,
                    acoustic_data=acoustic_data, calibrate=calibrate)
    flip_flags = {c["index"]: cue_distortion_flags(acoustic_data, c, pos)
                  for pos, c in enumerate(cues) if c["index"] in raw}
    clean_raw = {idx: val for idx, val in raw.items() if not flip_flags[idx]}
    cancelled = own_voice_guard(cues, speakers, p_female, clean_raw, line_prints, acoustic_data) \
        if line_prints is not None and clean_raw else {}
    if own_hints_out is not None:
        own_hints_out.extend(cancelled.values())
    active_flips = {idx for idx in raw if not flip_flags[idx] and idx not in cancelled}
    suppressed: set[int] = set()
    if smooth_monologue and raw:
        n = len(cues)
        for i, cue in enumerate(cues):
            idx = cue["index"]
            if idx not in raw or idx in cancelled:
                continue
            sid = cue.get("speaker")
            if not sid:
                continue
            prev_gap = _gap_ms(cues[i - 1], cue) if i > 0 and cues[i - 1].get("speaker") == sid else None
            next_gap = _gap_ms(cue, cues[i + 1]) if i + 1 < n and cues[i + 1].get("speaker") == sid else None
            prev_same = prev_gap is not None and prev_gap <= _MONOLOGUE_GAP_MS
            next_same = next_gap is not None and next_gap <= _MONOLOGUE_GAP_MS
            # a clean flip looks only at neighbours that really change; a blocked one at every flip heard
            flipped: Collection[int] = active_flips if idx in active_flips else raw.keys() - cancelled.keys()
            prev_flip = prev_same and cues[i - 1]["index"] in flipped
            next_flip = next_same and cues[i + 1]["index"] in flipped
            sandwiched = (prev_same and not prev_flip) and (next_same and not next_flip)
            mid_sentence = (
                prev_same
                and not prev_flip
                and prev_gap is not None
                and prev_gap <= _CONT_GAP_MS
                and not _ends_sentence_text(cues[i - 1])
                and _starts_continuation(cue)
                and not next_flip
            )
            if sandwiched or mid_sentence:
                suppressed.add(idx)

    changes = []
    for cue in cues:
        idx = cue["index"]
        if idx not in raw or idx in suppressed or idx in cancelled:
            continue
        sid = cue["speaker"]
        heard_g, p = raw[idx]
        if flip_flags[idx]:  # a distorted voice misleads the classifiers: leave the decision to a person
            if hints_out is not None:
                hints_out.append({"index": idx, "speaker": sid, "speaker_gender": known[sid], "heard_gender": heard_g,
                                  "p_female": round(p, 3), "acoustic_flags": list(flip_flags[idx])})
            continue
        cue["gender"] = heard_g
        cue["gender_by_voice"] = {"p_female": round(p, 3), "speaker_gender": known[sid]}
        changes.append({"index": idx, "speaker": sid, "speaker_gender": known[sid], "gender": heard_g,
                        "p_female": round(p, 3)})
    return changes


def host_speakers(speakers: list[dict[str, Any]]) -> set[str]:
    """Speakers whose card names them the host (``stt.run`` passes the cast's hosts instead)."""
    return {s["id"] for s in speakers if re.search(r"\bhost\b", str(s.get("role", "")).lower())}


def voice_p_female(cues: list[dict[str, Any]], audio: np.ndarray, offset_ms: float, estimator: Any,
                   device: str, cache_folder: Path | None = None) -> dict[int, float]:
    """p(female) per cue: audeering (raw female share on adult voices, 6 s centre crop) averaged with the
    voice-print classifier; child voices (``p_child >= 0.5``) abstain.

    With ``cache_folder`` (the episode folder) the voice prints are kept in its ``line_prints.gender.<model>.npz``
    (``stt.line_prints``) by line time, so a rerun or renumbered lines do not embed again; when every line is there
    the voice-print model is not loaded at all."""
    from stt.audio import SAMPLE_RATE

    classifier, weights = gender_files()
    data = np.load(classifier)
    weights_sha256 = ""
    if "embedding_sha256" in data or cache_folder is not None:
        weights_sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
    if "embedding_sha256" in data:
        if str(data["embedding_sha256"]) != weights_sha256:
            raise ValueError(f"Gender classifier does not match its voice-print weights: {classifier}, {weights}")
    log.info("gender classifier loaded: path=%s sha256=%s", classifier,
             hashlib.sha256(classifier.read_bytes()).hexdigest())
    settings = {"max_s": float(data["max_s"]), "bucket_s": float(data["bucket_s"]), "min_s": float(data["min_s"])}
    clips: dict[int, np.ndarray] = {}
    spans: dict[int, tuple[int, int]] = {}
    for cue in cues:
        begin, end = (cue["start"] - offset_ms) / 1000, (cue["end"] - offset_ms) / 1000
        piece = audio[max(0, int(begin * SAMPLE_RATE)):max(0, int(end * SAMPLE_RATE))]
        if len(piece) >= SAMPLE_RATE * OVERRIDE_MIN_MS // 1000:
            clips[cue["index"]] = piece.astype(np.float32)
            spans[cue["index"]] = (int(cue["start"]), int(cue["end"]))
    if not clips:
        return {}
    ids = list(clips)
    model_name = str(data["model"])

    def embed(part: list[int]) -> np.ndarray:
        from stt.refine_speakers import WespeakerTorch

        return voice_prints(WespeakerTorch(model_name, device).model.eval(), [clips[i] for i in part],
                            device=device, **settings)

    if cache_folder is None:
        prints = embed(ids)
    else:
        from stt.line_prints import LinePrintCache

        cache = LinePrintCache.open(Path(cache_folder), f"gender.{model_name}",
                                    audio_path=Path(cache_folder) / "audio.wav", offset_ms=offset_ms,
                                    model_sha256=weights_sha256, max_s=settings["max_s"], min_s=settings["min_s"],
                                    bucket_s=settings["bucket_s"])
        by_span: dict[tuple[int, int], int] = {}
        for i in ids:
            by_span.setdefault(spans[i], i)  # lines of the same time share one clip
        known = cache.get_or_compute(list(by_span), lambda missing: embed([by_span[s] for s in missing]))
        ids = [i for i in ids if spans[i] in known]
        if not ids:
            return {}
        prints = np.stack([known[spans[i]] for i in ids])
    ours = 1.0 / (1.0 + np.exp(-(prints @ data["w"] + float(data["b"]))))
    n = int(settings["max_s"] * SAMPLE_RATE)
    out = {}
    for i, p_ours in zip(ids, ours):
        _, probs = estimator.predict(crop(clips[i], n) if len(clips[i]) > n else clips[i])
        if adult_female_share(probs) is None:  # a child's voice (or nothing usable): no say on the line's gender
            continue
        # keep raw probs[0] on adult voices so the Survivor-calibrated 0.9 threshold stays unchanged
        out[i] = (float(p_ours) + float(probs[0])) / 2
    return out


def adult_female_share(probs: Any) -> float | None:
    """Female share among the adult classes of audeering's ``[female, male, child]``; ``None`` when the voice is
    mostly a child's (>= 0.5) or the adult classes are empty: a child's voice is not a sign of either gender."""
    female, male, child = float(probs[0]), float(probs[1]), float(probs[2])
    adult = female + male
    if child >= 0.5 or adult <= 1e-6:
        return None
    return female / adult


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gender of the lines of speakers of unknown gender, from their voices")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--voice-override", type=float, default=OVERRIDE_P,
                        help="Speakers of known gender: change a line's gender when both models are this sure "
                             "(p_female >= x or <= 1 - x); 0 turns it off")
    parser.add_argument("--skip-speakers", default=None,
                        help="Speaker ids (comma separated) never changed by the override (the host); "
                             "default: speakers whose card role says host")
    parser.add_argument("--calibrate", action="store_true",
                        help="Pull p_female of short and distorted lines towards 0.5 before the override "
                             "(calibrate_p_female; off by default until measured)")
    parser.add_argument("--no-own-voice-guard", action="store_true",
                        help="Disable the own-speaker voice-print guard of known-gender overrides")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    subs_path, speakers_path = args.folder / "subs.en.json", args.folder / "speakers.json"
    cues, speakers = load_json(subs_path), load_json(speakers_path)
    unknown = {s["id"] for s in speakers if s.get("gender") not in ("male", "female")}
    todo = [c for c in cues if c.get("speaker") in unknown and c["duration"] >= MIN_MS]
    p_female: dict[int, float] = {}
    threshold = args.voice_override
    own = [c for c in cues if c.get("speaker") and c["speaker"] not in unknown and c["duration"] >= OVERRIDE_MIN_MS]
    classifier, weights = gender_files() if threshold else (CLASSIFIER, VOICE_WEIGHTS)
    if threshold and not (classifier.exists() and weights.exists()):
        log.warning("gender override skipped: %s or %s is missing (see scripts/speaker_training/train_gender.py)",
                    classifier, weights)
        threshold = 0.0
    voice_p: dict[int, float] = {}
    if todo or (threshold and own):
        from stt.audio import SAMPLE_RATE, read_wav
        from stt.voice import AgeGenderEstimator

        audio = read_wav(args.folder / "audio.wav")
        source = args.folder / "source.json"  # a test piece: audio.wav starts at its "start" (seconds)
        offset_ms = float(load_json(source).get("start") or 0.0) * 1000 if source.exists() else 0.0
        estimator = AgeGenderEstimator(device=args.device)
        estimator.load()
        if threshold and own:
            voice_p = voice_p_female(own, audio, offset_ms, estimator, args.device, cache_folder=args.folder)
        for cue in todo:
            begin, end = cue["start"] - offset_ms, min(cue["end"], cue["start"] + MAX_MS) - offset_ms
            piece = audio[max(0, int(begin / 1000 * SAMPLE_RATE)):max(0, int(end / 1000 * SAMPLE_RATE))]
            if len(piece) < SAMPLE_RATE // 2:
                continue
            _, probs = estimator.predict(piece.astype(np.float32))
            if adult_female_share(probs) is None:
                continue
            p_female[cue["index"]] = round(float(probs[0]), 3)
    from stt.acoustic import cues_fingerprint, load_acoustic

    acoustic_path = args.folder / "acoustic.json"
    acoustic_data: dict[str, Any] | None = None
    if acoustic_path.exists():
        acoustic_data = load_acoustic(acoustic_path, cues=cues)
        if acoustic_data is None:
            log.warning("line gender: %s is unreadable or out of sync with the subtitles; distortion checks skipped",
                        acoustic_path)
    voted, lines = decide(cues, speakers, p_female, acoustic_data=acoustic_data)
    changed = apply(cues, speakers, voted, lines)
    hosts = set(args.skip_speakers.split(",")) if args.skip_speakers else host_speakers(speakers)
    distorted_hints: list[dict[str, Any]] = []
    own_hints: list[dict[str, Any]] = []
    line_prints: dict[int, np.ndarray] | None = None
    raw_candidates = raw_flips(cues, speakers, voice_p, threshold or 2.0, hosts,
                               acoustic_data=acoustic_data, calibrate=args.calibrate)
    clean_candidates = {
        c["index"] for pos, c in enumerate(cues)
        if c["index"] in raw_candidates and not cue_distortion_flags(acoustic_data, c, pos)
    }
    if not args.no_own_voice_guard and clean_candidates:
        from stt import voice_audit
        from stt.line_prints import LinePrintCache
        from stt.own_voice import is_plain_cue

        model_sha = voice_audit.model_sha256()
        if model_sha.startswith("missing:"):
            log.warning("line gender: %s weights missing (%s); own-voice guard skipped", voice_audit.MODEL, model_sha)
        else:
            try:
                cache = LinePrintCache.open(args.folder, voice_audit.CACHE_KEY, audio_path=args.folder / "audio.wav",
                                            offset_ms=offset_ms, model_sha256=model_sha,
                                            max_s=voice_audit.MAX_S, min_s=voice_audit.MIN_S)
                known_ids = {s["id"] for s in speakers if s.get("gender") in ("male", "female")}
                by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
                needed_ids: set[int] = set(clean_candidates)
                for pos, cue in enumerate(cues):
                    idx, sid = cue["index"], cue.get("speaker")
                    if sid in known_ids and idx in voice_p and math.isfinite(voice_p[idx]) \
                            and idx not in raw_candidates and _duration_ms(cue) >= OVERRIDE_MIN_MS \
                            and is_plain_cue(cue) and not cue.get("on_screen") \
                            and " ".join(cue.get("text") or []).strip() \
                            and not cue_distortion_flags(acoustic_data, cue, pos):
                        by_speaker[sid].append(cue)
                for lines_of_sid in by_speaker.values():
                    for cue in sorted(lines_of_sid, key=lambda c: -_duration_ms(c))[:CENTROID_LINES]:
                        needed_ids.add(cue["index"])
                printable = [c for c in cues if c["index"] in needed_ids and _duration_ms(c) >= OVERRIDE_MIN_MS]
                spans = [(int(c["start"]), int(c["end"])) for c in printable]
                found = voice_audit.span_prints(spans, audio, voice_audit.LazyEmbedder(args.device), cache,
                                                offset_ms / 1000)
                line_prints = {c["index"]: found[span] for c, span in zip(printable, spans) if span in found}
            except Exception as exc:  # noqa: BLE001 - guard degrades cleanly if voice embedder cannot run
                log.warning("line gender: own-voice guard skipped (%s)", exc)
                line_prints = None
    swapped = override(cues, speakers, voice_p, threshold or 2.0, hosts,  # 2.0: never sure, only clears old marks
                       acoustic_data=acoustic_data, hints_out=distorted_hints, calibrate=args.calibrate,
                       line_prints=line_prints, own_hints_out=own_hints)
    save_json(speakers_path, speakers)
    save_json(subs_path, cues)
    # cues_sha1: stt.review checks that the hints below belong to the subtitles it reads
    save_json(args.folder / "line_gender.json", {"cues_sha1": cues_fingerprint(cues),
                                                 "unknown_speakers": sorted(unknown), "voted": voted,
                                                 "lines": {str(k): v for k, v in lines.items()},
                                                 "p_female": {str(k): v for k, v in p_female.items()},
                                                 "voice_override": {"threshold": threshold, "hosts": sorted(hosts),
                                                                    "judged": len(voice_p), "changed": len(swapped),
                                                                    "cues": swapped,
                                                                    "distorted_hints": distorted_hints,
                                                                    "own_voice_hints": own_hints}})
    log.info("line gender: %d unknown speakers, %d voted %s, %d more lines from their own voice, %d cues changed; "
             "known speakers: %d lines judged by voice, %d changed", len(unknown), len(voted), voted, len(lines),
             changed, len(voice_p), len(swapped))
    if distorted_hints:
        log.info("line gender: %d distorted lines (radio, shout, echo) kept their speaker's gender, left as review "
                 "hints", len(distorted_hints))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
