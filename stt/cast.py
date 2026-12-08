"""The cast of a season from the web: names, spelling, gender and relations of everyone who speaks.

Once per season (``<out-root>/<folder>.cast.json``) a model reads the show and season off the folder
and file names and lists the cast from one of two sources, per model of ``--model`` (tried in
order, the next one when one fails or refuses):

- a model id ending in ``:online`` searches the web itself (OpenRouter's web search, paid; the shared
  default lists gpt-6-luna and Claude Haiku this way as backups after gpt-6.1-sol; a run that may not pay
  leaves them out, see ``utils.llm_route``);
- any other model gets the English Wikipedia article of the season: it names up to three
  searches, picks the article among the hits, and lists the cast from the article's text (the
  program fetches the pages; the model never browses). Through the OpenCode login of a
  subscription this costs nothing. gpt-6.1-sol this way (29.10, 3 requests, 20-30 s a season):
  S51 (fall 2026, after the model's training) the same 21 castaways + host as the web search;
  S29 the same 19 ("Dale Wentworth" where the web search wrote "Bradley "Dale" Wentworth"); S20
  the same 21 + the 6 loved ones of the family visit; Australian Survivor S10 "Heroes V Villains",
  24 + host. A gender the article does not give is left out (S51 Ori Jean-Charles; the web search
  said female, the voice says male).

The glossary takes the cast's spellings, the speaker naming gets the cast as evidence, and after
naming every speaker is checked against it (``check_speakers``):

- a name that is another spelling of a cast member's name becomes the cast's spelling ("John
  Misch" -> "Jon Misch"); nicknames stay as they are;
- a name not in the cast is listed (likely an ASR mistake or a one-off guest);
- a gender that contradicts the cast is listed, never changed: the web can be wrong too (S10:
  Stevie Khouw came back "female" from luna, S29 Reed Kelly "female" from Haiku; the voice and the
  transcript said male, correctly).

S29 (San Juan del Sur): 18 contestants + host with their relations (twins, mother and daughter,
couples) in 14-20 s for $0.01-0.02; Australian Survivor S10: 25 people, $0.01-0.03. On the S10
SDH speaker labels (E01, E12, E16) the names were as right with the cast as without it (gpt-6.1-sol
and gpt-6-luna, three runs each); on S29E01-E04 the names were already right.

    subs_env/bin/python -m stt.cast output/stt/<episode> --cast output/stt/<folder>.cast.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from stt.llm import OpenRouterClient
from stt.runner import load_json, save_json
from utils.llm_route import LLMStop, PaidDown, PaidNotAllowed, SubscriptionDown, paid_allowed, split_route

log = logging.getLogger("stt.cast")

# tried in order: another vendor answers when one refuses or fails (Claude Haiku: S29 as complete)
DEFAULT_MODELS = ["openrouter:openai/gpt-6-luna:online", "openrouter:anthropic/claude-haiku-5.5:online"]
MIN_PEOPLE = 3  # fewer is a refusal or a wrong show, not a cast
SYSTEM_PROMPT = """You compile the cast of one season of a TV show for a dubbing pipeline. Use web search.
The user gives the video folder and file names (they name the show and season) and names heard
in the episodes (automatic speech recognition: may be misspelled).
Return every person who speaks in the season: hosts, narrators, contestants (all of them, also
those voted out early) and regular guests. For each give the name the person goes by on the show
in its most common spelling ("Dale Wentworth", not "Bradley \"Dale\" Wentworth"), other
spellings/nicknames, gender ("male"/"female"), role, and relations to other
cast members (couple, twins, mother of, ...). For a contestant the role also names every tribe they
were in, in order, and how and in which episode they left: "Contestant; Pagong and Rattana tribes;
voted out in episode 9, jury member" or "Contestant; Tagi tribe; winner".
Do not invent people; omit what you cannot verify.
Answer JSON only: {"show": "...", "season": "...", "cast": [{"name": "...", "aliases": [...],
"gender": "...", "role": "...", "relations": "..."}], "sources": ["<url>", ...]}"""

CAST_KINDS = ("survivor", "teams", "anime", "generic")
CAST_SCOPES = ("season", "show")
_ASK = {  # who to list and what the role says, per kind of show (``show.cast_kind``); survivor is SYSTEM_PROMPT itself
    "teams": """Return every person who speaks in the {unit}: hosts, narrators, every racer of every team (also the
teams eliminated first) and regular guests. A team is two people (couple, siblings, friends, parent and child).
For each person give the name the person goes by on the show in its most common spelling, other spellings/nicknames,
gender ("male"/"female"), role and relations. The role names the team and its partner and how the team left:
"Racer; team with Brennan (best friends); winners" or "Racer; team with Jon (dating); eliminated in leg 3".
Never list a team ("Rob & Brennan") as one person: list each member separately.""",
    "anime": """Return every character who speaks in the {unit}: main, supporting and recurring characters and the
narrator. For each character give the name the character goes by in the official English release in its most
common spelling, other spellings/nicknames (the Japanese name in Latin letters too), gender of the character
("male"/"female", as written in the story, not of the voice actor), role ("Main character", "Supporting
character; the hero's teacher", "Recurring villain") and relations to other characters. List characters, not voice
actors: one actor who voices two characters gives two separate entries, never one.""",
    "generic": """Return every person who speaks in the {unit}: hosts, narrators, the main cast and regular guests.
For each give the name the person goes by on the show in its most common spelling, other spellings/nicknames, gender
("male"/"female"), role ("Host", "Main cast; judge", "Guest") and relations to other cast members.""",
}
_HEAD = {"season": "You compile the cast of one season of a TV show for a dubbing pipeline. Use web search.",
         "show": "You compile the cast of a TV show (all its seasons) for a dubbing pipeline. Use web search."}
_INPUT = """The user gives the video folder and file names (they name the show{season}) and names heard
in the episodes (automatic speech recognition: may be misspelled)."""
_ANSWER = """Do not invent people; omit what you cannot verify.
Answer JSON only: {"show": "...", "season": "...", "cast": [{"name": "...", "aliases": [...],
"gender": "...", "role": "...", "relations": "..."}], "sources": ["<url>", ...]}"""


def cast_prompt(kind: str = "survivor", scope: str = "season") -> str:
    """The web-search prompt for a kind of show (``show.cast_kind``) and scope (``show.cast_scope``); Survivor per
    season is exactly ``SYSTEM_PROMPT``."""
    if kind not in CAST_KINDS or scope not in CAST_SCOPES:
        raise ValueError(f"cast kind {kind!r} / scope {scope!r}: expected {CAST_KINDS} / {CAST_SCOPES}")
    if kind == "survivor" and scope == "season":
        return SYSTEM_PROMPT
    unit = "season" if scope == "season" else "show (all seasons)"
    ask = SYSTEM_PROMPT.split("\n", 3)[3].split("Do not invent")[0].strip() if kind == "survivor" else _ASK[kind]
    if kind == "survivor":
        ask = ask.replace("in the season", f"in the {unit}")
    return "\n".join([_HEAD[scope], _INPUT.format(season=" and season" if scope == "season" else ""),
                      ask.format(unit=unit) if kind != "survivor" else ask, _ANSWER])


def wiki_prompts(kind: str = "survivor", scope: str = "season") -> tuple[str, str, str]:
    """(find, pick, cast) prompts of the Wikipedia lookup; Survivor per season gives the original three."""
    if kind == "survivor" and scope == "season":
        return WIKI_FIND_PROMPT, WIKI_PICK_PROMPT, WIKI_CAST_PROMPT
    cast = _wiki_cast_prompt(cast_prompt(kind, scope))
    if scope == "season":
        return WIKI_FIND_PROMPT, WIKI_PICK_PROMPT, cast
    find = ("You find the English Wikipedia article that lists the cast or characters of a TV show.\n"
            "The user gives the video folder and file names (they name the show). Give up to three Wikipedia search\n"
            "queries, the most likely first (\"List of <show> characters\", the show's own article).\n"
            'Answer JSON only: {"queries": ["...", ...]}')
    pick = ("You pick the English Wikipedia article that lists the cast or characters of a TV show.\n"
            "The user gives the video folder and file names and the hits of a Wikipedia search (title: snippet).\n"
            'Answer JSON only: {"title": "<exact title>"} or {"title": null} when no hit lists them.')
    return find, pick, cast


def fetch_cast(client: OpenRouterClient, folder_name: str, file_name: str, heard: list[str], *,
               kind: str = "survivor", scope: str = "season") -> dict[str, Any]:
    prompt = f"Folder: {folder_name}\nFile: {file_name}\nNames heard: {', '.join(heard) or '-'}"
    answer = client.chat_json(cast_prompt(kind, scope), prompt)
    cast = [p for p in (answer.get("cast") or []) if isinstance(p, dict) and p.get("name")]
    return {"show": answer.get("show"), "season": answer.get("season"), "cast": cast,
            "sources": answer.get("sources") or [], "model": client.model, "usage": client.usage.to_dict()}


WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_CHARS = 60000  # article text given to the model (a season article without references: 20-40k)
WIKI_FIND_PROMPT = """You find the English Wikipedia article about one season of a TV show.
The user gives the video folder and file names (they name the show and season). Give up to three
Wikipedia search queries, the most likely first; the article's exact title if you know it
("Survivor: San Juan del Sur", "Australian Survivor: Heroes V Villains"), else the title such
articles usually have ("Survivor 51"). Answer JSON only: {"queries": ["...", ...]}"""
WIKI_PICK_PROMPT = """You pick the English Wikipedia article about one season of a TV show.
The user gives the video folder and file names and the hits of a Wikipedia search (title: snippet).
Answer JSON only: {"title": "<exact title of the season's own article>"} or {"title": null} when no
hit is that season's article (a list of contestants or the show's main article is not)."""


def _wiki_cast_prompt(prompt: str) -> str:
    return prompt.replace(
        "Use web search.",
        "Use the Wikipedia article the user gives (wikitext); list only people it names, gender from\n"
        "the article (pronouns) or from the name when clear.").replace(
        ', "sources": ["<url>", ...]}', "}")


WIKI_CAST_PROMPT = _wiki_cast_prompt(SYSTEM_PROMPT)


def _wiki_get(params: dict[str, Any]) -> dict[str, Any]:
    url = WIKI_API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    request = urllib.request.Request(url, headers={"User-Agent": "subs-voiceover-stt/1.0 (season cast lookup)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def article_text(wikitext: str, limit: int = WIKI_CHARS) -> str:
    """Wikitext without references and comments (most of an article's size), cut to ``limit``."""
    text = re.sub(r"<!--.*?-->", "", wikitext, flags=re.S)
    text = re.sub(r"<ref[^>/]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    return text[:limit]


def wiki_cast(client: OpenRouterClient, folder_name: str, file_name: str, heard: list[str],
              wiki: Callable[[dict[str, Any]], dict[str, Any]] = _wiki_get, *, kind: str = "survivor",
              scope: str = "season") -> dict[str, Any]:
    """The cast from the season's Wikipedia article: the model names searches, picks the hit, reads it."""
    find_prompt, pick_prompt, cast_prompt_text = wiki_prompts(kind, scope)
    names = f"Folder: {folder_name}\nFile: {file_name}"
    queries = [str(q) for q in (client.chat_json(find_prompt, names).get("queries") or []) if q][:3]
    hits: dict[str, str] = {}
    for query in queries:
        for hit in wiki({"action": "query", "list": "search", "srsearch": query, "srlimit": 5})["query"]["search"]:
            hits.setdefault(hit["title"], re.sub(r"<[^>]+>", "", hit.get("snippet", "")))
    if not hits:
        raise RuntimeError(f"no Wikipedia hits for {queries}")
    listing = "\n".join(f"- {title}: {snippet}" for title, snippet in hits.items())
    title = client.chat_json(pick_prompt, f"{names}\nHits:\n{listing}").get("title")
    if title not in hits:
        raise RuntimeError(f"no Wikipedia article of the season among {list(hits)}")
    page = wiki({"action": "parse", "page": title, "prop": "wikitext", "redirects": 1})["parse"]
    prompt = (f"{names}\nNames heard: {', '.join(heard) or '-'}\n\nWikipedia article "
              f"\"{page['title']}\":\n{article_text(page['wikitext']['*'])}")
    answer = client.chat_json(cast_prompt_text, prompt)
    cast = [p for p in (answer.get("cast") or []) if isinstance(p, dict) and p.get("name")]
    url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_"))
    return {"show": answer.get("show"), "season": answer.get("season"), "cast": cast, "sources": [url],
            "model": client.model, "usage": client.usage.to_dict()}


def find_cast(models: list[str], folder_name: str, file_name: str, heard: list[str], *, kind: str = "survivor",
              scope: str = "season") -> dict[str, Any]:
    """The first answer with a real cast; a failure or refusal moves on to the next model.

    A model id ending in ``:online`` searches the web itself; any other reads the Wikipedia article.
    """
    errors = []
    for n, model in enumerate(models):
        try:
            lookup = fetch_cast if split_route(model)[1].endswith(":online") else wiki_cast
            options = {} if kind == "survivor" and scope == "season" else {"kind": kind, "scope": scope}
            cast = lookup(OpenRouterClient(model, reasoning="low"), folder_name, file_name, heard, **options)
        except PaidNotAllowed:
            raise  # the run may not pay: it stops
        except (SubscriptionDown, PaidDown) as error:
            # another model may still answer; a paid one is never tried when this run may not pay; the run stops only
            # when no model of the list is left to try
            rest = models[n + 1:]
            if not any(paid_allowed() or split_route(m)[0][:1] == ["opencode"] for m in rest):
                raise
            errors.append(f"{model}: {type(error).__name__}")
            log.warning("cast: %s did not answer (%s), trying the next model", model, type(error).__name__)
            continue
        except LLMStop:
            raise
        except Exception as error:  # noqa: BLE001 - the next model may answer
            errors.append(f"{model}: {error}"[:300])
            log.warning("cast: %s failed: %s", model, error)
            continue
        if len(cast["cast"]) >= MIN_PEOPLE:
            return {**cast, **({"failed": errors} if errors else {}),
                    **({"kind": kind, "scope": scope} if kind != "survivor" or scope != "season" else {})}
        errors.append(f"{model}: {len(cast['cast'])} people")
        log.warning("cast: %s found %d people, trying the next model", model, len(cast["cast"]))
    raise RuntimeError("no model found the cast: " + "; ".join(errors))


def cast_text(cast: dict[str, Any]) -> str:
    """The cast as prompt lines: name (aliases) - gender, role; relations."""
    lines = []
    for p in cast.get("cast", []):
        aliases = f" ({', '.join(p['aliases'])})" if p.get("aliases") else ""
        relations = f"; {p['relations']}" if str(p.get("relations") or "").lower() not in ("", "none", "null", "-") else ""
        lines.append(f"- {p['name']}{aliases} - {p.get('gender') or '?'}, {p.get('role') or '?'}{relations}")
    return f"{cast.get('show') or ''} {cast.get('season') or ''}".strip() + ":\n" + "\n".join(lines)


def find_member(name: str, cast: dict[str, Any]) -> dict[str, Any] | None:
    """The one cast member a name refers to (exact name, exact alias, exact single-token first/last name, then
    spellings); None if none or ambiguous ("John" with a John Rocker and a Jon Misch in the cast)."""
    from stt.voice_bank import same_person

    low = name.strip().casefold()
    if not low:
        return None
    members = [p for p in cast.get("cast", []) if p.get("name")]
    exact_name = [p for p in members if str(p["name"]).strip().casefold() == low]
    if len(exact_name) == 1:
        return exact_name[0]
    if exact_name:
        return None
    exact_alias = [p for p in members if any(str(a).strip().casefold() == low for a in p.get("aliases") or [])]
    if len(exact_alias) == 1:
        return exact_alias[0]
    if exact_alias:
        return None
    tokens = re.findall(r"[^\W\d_]+", low)
    if len(tokens) == 1:
        tok = tokens[0]
        # Exact first-name match (across canonical names and aliases) beats fuzzy matches to another member
        # ("Sophie" -> Sophie Segreti, not Sophi Balerdi; "John" stays ambiguous between Jon/John Misch & John Rocker).
        exact_first = [p for p in members
                       if any((parts := re.findall(r"[^\W\d_]+", str(cand).casefold())) and parts[0] == tok
                              for cand in [p["name"], *(p.get("aliases") or [])])]
        if len(exact_first) == 1:
            return exact_first[0]
        if exact_first:
            return None
    found = [person for person in members
             if any(same_person(name, candidate) for candidate in [person["name"], *(person.get("aliases") or [])])]
    return found[0] if len(found) == 1 else None


def distinct_cast_members(a: str, b: str, cast: dict[str, Any] | None) -> bool:
    """True when ``cast`` maps ``a`` and ``b`` to two different canonical cast members (e.g. Brenda vs Brennan)."""
    if not cast or not a or not b:
        return False
    ma, mb = find_member(a, cast), find_member(b, cast)
    return ma is not None and mb is not None and ma["name"] != mb["name"]


def _label_key(text: str) -> str:
    """Letters and digits only, lower case: "B.B." / "B.B" / "b b" are one key."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def host_member(cast: dict[str, Any]) -> dict[str, Any] | None:
    """The season's host: the one cast member whose role names a host (a reunion or guest host does not count
    while a main host exists); None when there is none or several."""
    hosts = [p for p in cast.get("cast", []) if re.search(r"\bhost\b", str(p.get("role") or "").lower())]
    main = [p for p in hosts if not re.search(r"reunion|guest|co-?host|former", str(p.get("role") or "").lower())]
    found = main or hosts
    return found[0] if len(found) == 1 else None


def member_for_label(label: str, cast: dict[str, Any]) -> dict[str, Any] | None:
    """The cast member a subtitle label ("SEAN", "B.B", "RICH", "_HOST") stands for: the host label gives the host;
    else the full name or an alias, then a first name, surname or alias word that only one member has, then a
    spelling variant (``find_member``). None when no member or several fit."""
    from stt.subtitles import HOST

    people = [p for p in cast.get("cast", []) if p.get("name")]
    key = _label_key(label)
    if label == HOST or key == "host":
        return host_member(cast)
    if len(key) < 2:
        return None
    whole = [p for p in people if key in {_label_key(n) for n in [p["name"], *(p.get("aliases") or [])]}]
    if len(whole) == 1:
        return whole[0]
    if whole:
        return None
    words = [p for p in people if key in {_label_key(w) for n in [p["name"], *(p.get("aliases") or [])] for w in n.split()}]
    if words:
        return words[0] if len(words) == 1 else None
    parts = [_label_key(w) for w in label.replace(".", ". ").split() if _label_key(w)]
    if len(parts) == 2 and len(parts[1]) == 1:  # "JEFF V." of two Jeffs (S02): the first name and the surname's initial
        initial = [p for p in people if len(p["name"].split()) > 1 and _label_key(p["name"].split()[0]) == parts[0]
                   and _label_key(p["name"].split()[-1]).startswith(parts[1])]
        if len(initial) == 1:
            return initial[0]
    member = find_member(label.title(), cast)
    if member is not None and len(key) < 5:
        import difflib

        candidates = [_label_key(w) for n in [member["name"], *(member.get("aliases") or [])] for w in n.split()]
        if not any(difflib.SequenceMatcher(a=key, b=c).ratio() >= 0.85 for c in candidates if c):
            return None  # short uncast SDH label ("ERIN" vs "Eric"): do not hijack a different short name
    return member


def check_speakers(speakers: list[dict[str, Any]], cast: dict[str, Any]) -> list[str]:
    """Cast spellings for named speakers; notes on names not in the cast and gender conflicts."""
    from stt.voice_bank import same_person

    notes = []
    for s in speakers:
        if not s.get("name") or not s.get("cues"):
            continue
        member = find_member(s["name"], cast)
        if member is None:
            s["cast_check"] = "not in cast"
            notes.append(f"{s['id']} {s['name']}: not in the cast (or ambiguous)")
            continue
        # the cast's spelling of the same name; a nickname ("Felicity" / "Flick") stays as the LLM chose
        # it, so the voice bank does not get two names for one person
        if s["name"] != member["name"] and same_person(s["name"], member["name"]):
            notes.append(f"{s['id']} {s['name']} -> {member['name']} (cast spelling)")
            s["name"] = member["name"]
        if member.get("gender") in ("male", "female") and s.get("gender") in ("male", "female") \
                and member["gender"] != s["gender"]:
            s["cast_check"] = f"cast says {member['gender']}"
            notes.append(f"{s['id']} {s['name']}: voice/text say {s['gender']}, the cast {member['gender']}")
        else:
            s.pop("cast_check", None)
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find the cast of a season (web search or Wikipedia, once per season)")
    parser.add_argument("folder", type=Path, help="Episode output folder (its source.json names the video)")
    parser.add_argument("--cast", type=Path, required=True, help="Season cast JSON to write (kept if it exists)")
    parser.add_argument("--model", default=",".join(DEFAULT_MODELS),
                        help="Models, comma-separated, the next one if one fails or refuses: ids ending in "
                             "':online' search the web, others read the season's Wikipedia article")
    parser.add_argument("--force", action="store_true", help="Look up again even if the cast file exists")
    parser.add_argument("--cast-kind", default="survivor", choices=CAST_KINDS,
                        help="Kind of show (show.cast_kind): what the cast lists (castaways, racing teams, characters)")
    parser.add_argument("--cast-scope", default="season", choices=CAST_SCOPES,
                        help="One season's cast, or the whole show's (show.cast_scope)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    if args.cast.exists() and not args.force:
        log.info("cast: %s exists", args.cast)
        return 0
    media = Path(load_json(args.folder / "source.json")["media"])
    glossary = args.folder / "glossary.json"
    heard = [e["en"] for e in load_json(glossary) if e.get("type") == "person"] if glossary.exists() else []
    options = ({} if args.cast_kind == "survivor" and args.cast_scope == "season"
               else {"kind": args.cast_kind, "scope": args.cast_scope})
    cast = find_cast([m for m in args.model.split(",") if m], media.parent.name, media.name, heard, **options)
    save_json(args.cast, cast)
    log.info("cast: %s %s, %d people -> %s (%s)", cast["show"], cast["season"], len(cast["cast"]), args.cast,
             cast["usage"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
