"""Blind listening tool: discovery of the four pack layouts, blind isolation, Range, ratings and decoding."""

from __future__ import annotations

import builtins
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import threading
import urllib.error
import urllib.request
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ui import blind_decode, blind_listen
from ui.blind_listen import (
    BlindListenApp,
    ManifestGroup,
    ManifestVariant,
    analyze,
    discover,
    make_server,
    parse_range,
    write_pack_manifest,
)
from utils.ffmpeg import ffmpeg_exe

SECRETS = ("SECRET_alpha_model", "SECRET_beta_model", "SECRET_gamma_model", "SECRET_delta_model",
           "Секретная легенда", "SECRET_flagged_reason")
REAL_ROOT = Path("/media/angrybear/new_large_storage/Survivor/STT_listen_2026-11-25_sound")


# ------------------------------------------------------------------------------------------ fixtures


def make_wav(path: Path, seconds: float = 0.5, freq: float = 440.0, rate: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * n / rate)))
                      for n in range(int(seconds * rate)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)
    return path


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def make_groups_pack(folder: Path) -> Path:
    """02/03-style: sub-folders with 00_ reference + A/B/C(/D) and a groups-list key."""
    for name, letters in (("01_S51E01_Devin_short", "ABC"), ("02_S01E01_Sue_long", "ABCD")):
        make_wav(folder / name / "00_actor_original_en.wav", 0.8, 300)
        for number, letter in enumerate(letters):
            make_wav(folder / name / f"{letter}.wav", 0.5, 400 + 50 * number)
    (folder / "README.txt").write_text(
        "Слепое сравнение: чистка референсов.\n\nСписок папок:\n"
        "  01_S51E01_Devin_short/ (3 вар. A–C) — Devin (S51E01): «Нельзя.»\n"
        "  02_S01E01_Sue_long/ (4 вар. A–D) — Sue (S01E01): «Думать надо!»\n", encoding="utf-8")
    write_json(folder / "key.json", {
        "blind_set": folder.name, "seed": 1,
        "variants_legend": {"SECRET_alpha_model": "Секретная легенда"},
        "groups": [
            {"folder": "01_S51E01_Devin_short", "episode": "S51E01", "speaker": "Devin", "kind": "short",
             "text": "Нельзя.", "variants": {"A": {"variant": "SECRET_alpha_model"},
                                              "B": {"variant": "SECRET_beta_model"},
                                              "C": {"variant": "SECRET_gamma_model"}}},
            {"folder": "02_S01E01_Sue_long", "episode": "S01E01", "speaker": "Sue", "kind": "long",
             "text": "Думать надо!", "variants": {"A": {"variant": "SECRET_beta_model", "nfe": 16},
                                                   "B": {"variant": "SECRET_alpha_model"},
                                                   "C": {"variant": "SECRET_delta_model"},
                                                   "D": {"variant": "SECRET_gamma_model"}}},
        ]})
    return folder


def make_clips_pack(folder: Path) -> Path:
    """04-style: flat clips + list.txt + clips key."""
    for number in range(1, 4):
        make_wav(folder / f"clip_{number:02d}.wav", 0.3 + 0.1 * number, 500)
    (folder / "list.txt").write_text(
        "Сначала прослушайте все файлы.\n\n"
        "clip_01.wav | Спикер: Kimmi | Текст: Отскочило.\n"
        "clip_02.wav | Спикер: Jeff | Текст: Так вот.\n"
        "clip_03.wav | Спикер: не указан | Текст: текст не указан\n", encoding="utf-8")
    write_json(folder / "key.json", {"seed": 2, "selection": "SECRET_flagged_reason", "clips": [
        {"file": "clip_01.wav", "status": "flagged", "reasons": ["tail_noise"]},
        {"file": "clip_02.wav", "status": "clean", "reasons": []},
        {"file": "clip_03.wav", "status": "flagged", "reasons": ["abrupt_end"]},
    ]})
    return folder


def make_multitrack_pack(folder: Path) -> Path:
    """01-style: an .mkv with a video, two variant tracks and an "Оригинал" track, plus a scenes key."""
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "01_S51E01_loud_challenge.mkv"
    command = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=2",
               "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
               "-f", "lavfi", "-i", "sine=frequency=660:duration=2",
               "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
               "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:a",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
               "-metadata:s:a:0", "title=Вариант A", "-metadata:s:a:1", "title=Вариант B",
               "-metadata:s:a:2", "title=Оригинал", str(video)]
    subprocess.run(command, check=True)
    (folder / "README.txt").write_text(
        "Слепое сравнение звука.\n\n01_S51E01_loud_challenge.mkv — S51E01: испытание\n", encoding="utf-8")
    write_json(folder / "key.json", {"seed": 3, "scenes": [{
        "file": video.name,
        "scene": {"id": "S51E01_loud", "episode": "S51E01", "era": "S51 modern", "scene_type": "loud_challenge"},
        "mapping": {"A": {"variant_id": "SECRET_alpha_model", "description": "Секретная легенда"},
                    "B": {"variant_id": "SECRET_beta_model", "description": "beta"}}}]})
    return folder


def make_manifest_pack(folder: Path, sources: Path) -> Path:
    """A universal pack written by write_pack_manifest from files whose names reveal the model."""
    groups = []
    for number in range(2):
        variants = [ManifestVariant(name, make_wav(sources / f"{number}_{name}.wav", 0.4, 300 + 100 * i),
                                    description=f"desc {name}", facets={"kind": "short" if number else "long"})
                    for i, name in enumerate(("SECRET_alpha_model", "SECRET_beta_model", "SECRET_gamma_model"))]
        groups.append(ManifestGroup(f"g{number + 1:02d}", variants, title=f"Реплика {number + 1}", text="«Привет»",
                                    references=[("Образец голоса", make_wav(sources / f"ref{number}.wav", 0.6))],
                                    facets={"episode": f"S0{number + 1}E01"}))
    write_pack_manifest(folder, "Шаги синтеза", groups, description="Что слушать: мыло.", seed=7)
    return folder


@pytest.fixture()
def collection_root(tmp_path: Path) -> Path:
    root = tmp_path / "STT_listen_test"
    make_multitrack_pack(root / "01_mix")
    make_groups_pack(root / "02_groups")
    make_clips_pack(root / "04_clips")
    make_manifest_pack(root / "05_manifest", tmp_path / "sources")
    (root / "README.txt").write_text("Общий README.\n", encoding="utf-8")
    return root


class Server:
    def __init__(self, app: BlindListenApp) -> None:
        self.app = app
        self.httpd = make_server(app, "127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def request(self, path: str, body: Any = None, headers: dict[str, str] | None = None
                ) -> tuple[int, dict[str, str], bytes]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()

    def get_json(self, path: str) -> Any:
        status, _, body = self.request(path)
        assert status == 200, body
        return json.loads(body)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def server(collection_root: Path, tmp_path: Path) -> Iterator[Server]:
    app = BlindListenApp(collection_root, state_root=tmp_path / "state", cache_root=tmp_path / "cache")
    srv = Server(app)
    yield srv
    srv.close()


def pack_index(app: BlindListenApp, rel_id: str) -> int:
    return next(i for i, p in enumerate(app.collection.packs) if p.rel_id == rel_id)


# ------------------------------------------------------------------------------------------ discovery


def test_discover_groups_pack(tmp_path: Path) -> None:
    collection = discover(make_groups_pack(tmp_path / "02_groups"))
    assert not collection.is_collection
    pack = collection.packs[0]
    assert (pack.kind, pack.mode) == ("groups", "comparison")
    assert [g.id for g in pack.groups] == ["01_S51E01_Devin_short", "02_S01E01_Sue_long"]
    first, second = pack.groups
    assert [v.id for v in first.variants] == ["A", "B", "C"] and first.scale_max == 3
    assert [v.id for v in second.variants] == ["A", "B", "C", "D"] and second.scale_max == 4
    assert [r.label for r in first.references] == ["Ориентир: actor original en"]
    assert first.caption == "Devin (S51E01): «Нельзя.»"
    assert first.sync and all(v.sync for v in first.variants)
    assert not first.references[0].sync  # the reference is longer: played on its own


def test_discover_clips_pack(tmp_path: Path) -> None:
    pack = discover(make_clips_pack(tmp_path / "04_clips")).packs[0]
    assert (pack.kind, pack.mode) == ("clips", "single")
    assert len(pack.groups) == 1
    group = pack.groups[0]
    assert (group.scale_min, group.scale_max) == (1, 5)
    assert [v.id for v in group.variants] == ["clip_01", "clip_02", "clip_03"]
    assert group.variants[0].label == "clip_01 — Спикер: Kimmi | Текст: Отскочило."
    assert "Обрыв" in pack.tags and pack.scale_labels["1"] == "явный брак"


def test_discover_multitrack_pack_and_cache(tmp_path: Path) -> None:
    pack = discover(make_multitrack_pack(tmp_path / "01_mix")).packs[0]
    assert pack.kind == "multitrack"
    group = pack.groups[0]
    assert [v.id for v in group.variants] == ["A", "B"] and group.scale_max == 2
    assert [r.label for r in group.references] == ["Оригинал"]
    assert group.sync and group.video is not None
    assert group.caption == "S51E01: испытание"
    cache = tmp_path / "cache"
    blind_listen.build_multitrack_cache(group, cache)
    paths = [item.path for item in group.variants + group.references]
    assert all(p is not None and p.is_file() and p.suffix == ".m4a" for p in paths)
    assert group.video.path is not None and group.video.path.suffix == ".mp4"
    video_streams = blind_listen.probe_streams(group.video.path)
    assert [s.codec_type for s in video_streams] == ["video"]  # muted copy
    assert all(len(blind_listen.audio_streams(p)) == 1 for p in paths if p is not None)
    assert blind_listen.build_multitrack_cache(group, cache) == 0.0  # second time: from the cache
    assert not (tmp_path / "01_mix" / ".listen_cache").exists()


def test_manifest_pack_hides_names(tmp_path: Path) -> None:
    folder = make_manifest_pack(tmp_path / "pack", tmp_path / "sources")
    manifest_text = (folder / "blind_pack.json").read_text(encoding="utf-8")
    assert not any(secret in manifest_text for secret in SECRETS)
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    assert key["schema"] == "blind_key/1"
    assert sorted(v["name"] for v in key["groups"]["g01"]["variants"].values()) == [
        "SECRET_alpha_model", "SECRET_beta_model", "SECRET_gamma_model"]
    pack = discover(folder).packs[0]
    assert (pack.kind, pack.title) == ("manifest", "Шаги синтеза")
    group = pack.groups[0]
    assert [v.id for v in group.variants] == ["A", "B", "C"]
    assert all(v.path is not None and v.path.name == f"{v.id}.wav" for v in group.variants)
    assert group.references[0].label == "Образец голоса" and group.sync


def test_manifest_rejects_files_outside_pack(tmp_path: Path) -> None:
    folder = tmp_path / "pack"
    make_wav(folder / "A.wav")
    make_wav(tmp_path / "outside.wav")
    write_json(folder / "blind_pack.json", {"schema": "blind_pack/1", "title": "t", "groups": [
        {"id": "g", "variants": [{"id": "A", "file": "A.wav"}, {"id": "B", "file": "../outside.wav"}]}]})
    group = discover(folder).packs[0].groups[0]
    assert [v.id for v in group.variants] == ["A"]


def test_discover_collection(collection_root: Path) -> None:
    collection = discover(collection_root)
    assert collection.is_collection and collection.readme == "Общий README."
    assert [(p.rel_id, p.kind) for p in collection.packs] == [
        ("01_mix", "multitrack"), ("02_groups", "groups"), ("04_clips", "clips"), ("05_manifest", "manifest")]


def test_find_caption_variants() -> None:
    lines = ["  01_a/ (7 вар. A–G) — Carter: «Тут»", "01_ab — wrong", "clip_1.wav | Спикер: X | Текст: Y",
             "scene.mkv — S51: тихая сцена"]
    assert blind_listen.find_caption(lines, "01_a") == "Carter: «Тут»"
    assert blind_listen.find_caption(lines, "01_ab") == "wrong"
    assert blind_listen.find_caption(lines, "clip_1.wav") == "Спикер: X | Текст: Y"
    assert blind_listen.find_caption(lines, "scene.mkv", "scene") == "S51: тихая сцена"
    assert blind_listen.find_caption(lines, "missing") == ""


# ------------------------------------------------------------------------------------------ blind isolation


def test_no_key_data_before_decode(server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    touched: list[str] = []
    real_open = builtins.open
    real_path_open = pathlib.Path.open

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, os.PathLike)) and Path(file).name == "key.json":
            touched.append(str(file))
        return real_open(file, *args, **kwargs)

    def guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "key.json":
            touched.append(str(self))
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(pathlib.Path, "open", guarded_path_open)

    bodies: list[bytes] = []
    for path in ("/", "/api/packs"):
        status, _, body = server.request(path)
        assert status == 200
        bodies.append(body)
    for index, pack in enumerate(server.app.collection.packs):
        view = server.get_json(f"/api/pack?pack={index}")
        bodies.append(json.dumps(view, ensure_ascii=False).encode("utf-8"))
        for group in view["groups"]:
            first = group["variants"][0]
            server.request("/api/ratings", {"pack": index, "group": group["id"],
                                             "state": {"scores": {first["id"]: 1}, "comment": "ok"}})
            urls = [item["url"] for item in group["variants"] + group["references"]]
            if group["video"]:
                urls.append(group["video"]["url"])
            for url in urls:
                status, _, body = server.request(url)
                assert status == 200
                bodies.append(body)
        status, _, body = server.request(f"/api/ratings?pack={index}")
        bodies.append(body)
        status, _, body = server.request(f"/api/results?pack={index}")
        assert status == 404
        bodies.append(body)
        status, _, body = server.request("/api/decode", {"pack": index})  # no confirmation
        assert status == 400
        bodies.append(body)

    assert touched == []
    for body in bodies:
        text = body.decode("utf-8", errors="ignore")
        assert not any(secret in text for secret in SECRETS)

    # explicit decode opens the key and shows the names
    index = pack_index(server.app, "02_groups")
    status, _, body = server.request("/api/decode", {"pack": index, "confirm": True})
    assert status == 200
    assert "SECRET_alpha_model" in body.decode("utf-8")
    assert touched  # only now
    assert server.get_json("/api/packs")["packs"][index]["decoded"] is True
    assert "SECRET_alpha_model" in server.get_json(f"/api/results?pack={index}")["markdown"]


def test_cross_site_post_rejected(server: Server) -> None:
    status, _, _ = server.request("/api/decode", {"pack": 0, "confirm": True},
                                  headers={"Origin": "http://evil.example"})
    assert status == 403


# ------------------------------------------------------------------------------------------ HTTP media


def test_parse_range() -> None:
    assert parse_range(None, 100) is None
    assert parse_range("bytes=0-9", 100) == (0, 9)
    assert parse_range("bytes=90-", 100) == (90, 99)
    assert parse_range("bytes=-10", 100) == (90, 99)
    assert parse_range("bytes=50-500", 100) == (50, 99)
    assert parse_range("bytes=0-1,5-6", 100) is None
    with pytest.raises(ValueError):
        parse_range("bytes=100-", 100)
    with pytest.raises(ValueError):
        parse_range("bytes=9-3", 100)


def test_range_requests(server: Server) -> None:
    index = pack_index(server.app, "02_groups")
    url = server.get_json(f"/api/pack?pack={index}")["groups"][0]["variants"][0]["url"]
    file_path = server.app.collection.packs[index].groups[0].variants[0].path
    assert file_path is not None
    data = file_path.read_bytes()
    status, headers, body = server.request(url)
    assert status == 200 and body == data and headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Type"] == "audio/wav"
    status, headers, body = server.request(url, headers={"Range": "bytes=10-109"})
    assert status == 206 and body == data[10:110]
    assert headers["Content-Range"] == f"bytes 10-109/{len(data)}"
    status, headers, body = server.request(url, headers={"Range": "bytes=-16"})
    assert status == 206 and body == data[-16:]
    status, headers, _ = server.request(url, headers={"Range": f"bytes={len(data) + 5}-"})
    assert status == 416 and headers["Content-Range"] == f"bytes */{len(data)}"


def test_multitrack_media_served_from_cache(server: Server, tmp_path: Path) -> None:
    index = pack_index(server.app, "01_mix")
    group = server.get_json(f"/api/pack?pack={index}")["groups"][0]
    assert group["needs_prepare"] and group["sync"]
    assert server.request("/api/prepare", {"pack": index, "group": 0})[0] == 200
    status, headers, body = server.request(group["video"]["url"], headers={"Range": "bytes=0-99"})
    assert status == 206 and len(body) == 100 and headers["Content-Type"] == "video/mp4"
    status, headers, _ = server.request(group["references"][0]["url"])
    assert status == 200 and headers["Content-Type"] == "audio/mp4"
    assert list((tmp_path / "cache").rglob("*.m4a"))


# ------------------------------------------------------------------------------------------ ratings


def test_ratings_saved_and_cleaned(server: Server, tmp_path: Path) -> None:
    index = pack_index(server.app, "02_groups")
    state = {"scores": {"A": 3, "B": 9, "Z": 1, "C": True}, "notes": {"A": "чисто", "ref1": "тембр"},
             "tags": {"A": ["x"]}, "comment": "B шумит", "listened": ["A", "ref1", "nope"]}
    status, _, body = server.request("/api/ratings", {"pack": index, "group": "01_S51E01_Devin_short",
                                                      "state": state})
    assert status == 200
    reply = json.loads(body)
    assert reply["state"]["scores"] == {"A": 3}  # out of scale, unknown and bool scores dropped
    assert reply["state"]["notes"] == {"A": "чисто", "ref1": "тембр"}
    assert reply["state"]["listened"] == ["A", "ref1"]
    assert reply["progress"] == {"done": 0, "total": 2}
    saved_file = tmp_path / "state" / "02_groups" / "ratings.json"
    saved = json.loads(saved_file.read_text(encoding="utf-8"))
    assert saved["groups"]["01_S51E01_Devin_short"]["comment"] == "B шумит"
    full = {"scores": {"A": 3, "B": 1, "C": 2}}
    reply = json.loads(server.request("/api/ratings", {"pack": index, "group": "01_S51E01_Devin_short",
                                                       "state": full})[2])
    assert reply["progress"] == {"done": 1, "total": 2}
    assert server.request("/api/settings", {"pack": index, "unique_ranks": True})[0] == 200
    again = BlindListenApp(server.app.collection.root, state_root=tmp_path / "state")
    view = again.pack_view(index)
    assert view["unique_ranks"] is True
    assert view["ratings"]["01_S51E01_Devin_short"]["scores"] == {"A": 3, "B": 1, "C": 2}
    status, _, _ = server.request("/api/ratings", {"pack": index, "group": "nope", "state": {}})
    assert status == 404


# ------------------------------------------------------------------------------------------ decoding


def decode(pack: blind_listen.Pack, groups: dict[str, Any], out: Path) -> dict[str, Any]:
    ratings = blind_listen.empty_ratings(pack)
    ratings["groups"] = groups
    return blind_decode.decode_pack(pack, ratings, out)


def test_decode_groups_schema(tmp_path: Path) -> None:
    pack = discover(make_groups_pack(tmp_path / "02_groups")).packs[0]
    results = decode(pack, {
        "01_S51E01_Devin_short": {"scores": {"A": 3, "B": 1, "C": 3}, "notes": {"B": "шипит"},
                                  "comment": "A и C одинаковые"},
        "02_S01E01_Sue_long": {"scores": {"A": 4, "B": 2, "C": 1, "D": 3}},
    }, tmp_path / "out")
    stats = {s["name"]: s for s in results["summary"]["by_variant"]}
    alpha, beta, gamma, delta = (stats[f"SECRET_{n}_model"] for n in ("alpha", "beta", "gamma", "delta"))
    assert alpha["n"] == 2 and alpha["mean"] == 2.5 and alpha["median"] == 2.5
    assert alpha["top_1_count"] == 1 and alpha["mean_norm"] == pytest.approx((1 + 1 / 3) / 2, abs=1e-4)
    assert alpha["description"] == "Секретная легенда"
    assert beta["top_1_count"] == 1 and beta["last_count"] == 1 and beta["mean"] == 2.5
    assert gamma["top_1_count"] == 1  # tie for first place in group 1 counts for both
    assert delta["last_count"] == 1 and delta["n"] == 1
    assert gamma["mean_norm"] == pytest.approx((1 + 2 / 3) / 2, abs=1e-4)
    assert [s["name"] for s in results["summary"]["by_variant"]][:2] == ["SECRET_gamma_model", "SECRET_alpha_model"]
    by_facet = results["summary"]["by_facet"]
    assert set(by_facet) == {"episode", "kind"}
    assert by_facet["episode"]["S01E01"][0]["name"] == "SECRET_beta_model"
    first = results["groups"][0]
    assert first["winners"] == ["SECRET_alpha_model", "SECRET_gamma_model"]
    assert first["comment"] == "A и C одинаковые"
    assert results["notes"] == [{"group": "01_S51E01_Devin_short", "blind": "B", "name": "SECRET_beta_model",
                                 "note": "шипит"}]
    md = (tmp_path / "out" / "results_decoded.md").read_text(encoding="utf-8")
    assert "Общий рейтинг вариантов" in md and "| 1 | **SECRET_gamma_model** |" in md
    assert "A и C одинаковые" in md and "шипит" in md and "По категории «Серия»" in md
    saved = json.loads((tmp_path / "out" / "results_decoded.json").read_text(encoding="utf-8"))
    assert saved["key_schema"] == "groups" and saved["progress"] == {"done": 2, "total": 2}


def test_decode_scenes_schema(tmp_path: Path) -> None:
    pack = discover(make_multitrack_pack(tmp_path / "01_mix")).packs[0]
    results = decode(pack, {"01_S51E01_loud_challenge.mkv": {"scores": {"A": 1, "B": 2},
                                                             "notes": {"ref1": "оригинал громче"}}}, tmp_path)
    assert results["key_schema"] == "scenes"
    assert results["groups"][0]["winners"] == ["SECRET_beta_model"]
    assert results["groups"][0]["facets"] == {"episode": "S51E01", "era": "S51 modern",
                                              "scene_type": "loud_challenge"}
    assert results["summary"]["by_variant"][0]["name"] == "SECRET_beta_model"
    assert any(n["note"] == "оригинал громче" for n in results["notes"])


def test_decode_clips_schema(tmp_path: Path) -> None:
    pack = discover(make_clips_pack(tmp_path / "04_clips")).packs[0]
    results = decode(pack, {"all": {"scores": {"clip_01": 1, "clip_02": 5}, "tags": {"clip_03": ["Обрыв"]},
                                    "notes": {"clip_01": "хвост"}}}, tmp_path)
    assert results["key_schema"] == "clips" and results["mode"] == "single"
    crosstab = results["summary"]["ear_vs_key"]
    assert crosstab["flagged"]["defect"] == 2 and crosstab["clean"]["clean"] == 1
    reasons = results["summary"]["by_facet"]["reason"]
    assert reasons["tail_noise"][0]["mean"] == 1 and reasons["abrupt_end"][0]["defect"] == 1
    md = (tmp_path / "results_decoded.md").read_text(encoding="utf-8")
    assert "Сводка по ключу" in md and "| clip_01 | 1 |" in md and "хвост" in md


def test_decode_manifest_schema(tmp_path: Path) -> None:
    pack = discover(make_manifest_pack(tmp_path / "pack", tmp_path / "sources")).packs[0]
    key = json.loads((tmp_path / "pack" / "key.json").read_text(encoding="utf-8"))
    best = {gid: next(letter for letter, v in g["variants"].items() if v["name"] == "SECRET_gamma_model")
            for gid, g in key["groups"].items()}
    groups = {gid: {"scores": {letter: (3 if letter == best[gid] else 1) for letter in "ABC"}} for gid in best}
    results = decode(pack, groups, tmp_path / "out")
    assert results["key_schema"] == "blind_key/1"
    top = results["summary"]["by_variant"][0]
    assert top["name"] == "SECRET_gamma_model" and top["top_1_count"] == 2 and top["mean_norm"] == 1.0
    assert set(results["summary"]["by_facet"]) == {"episode", "kind"}


def test_analyze_cli_collection(collection_root: Path, tmp_path: Path) -> None:
    state = tmp_path / "state"
    pack = discover(collection_root / "02_groups").packs[0]
    (state / "02_groups").mkdir(parents=True)
    write_json(state / "02_groups" / "ratings.json", {"groups": {"01_S51E01_Devin_short": {"scores": {"A": 3}}}})
    assert pack.groups
    assert blind_listen.main([str(collection_root), "--analyze", "--state-dir", str(state)]) == 0
    for rel in ("01_mix", "02_groups", "04_clips", "05_manifest"):
        assert (state / rel / "results_decoded.json").is_file()
        assert (state / rel / "results_decoded.md").is_file()
    combined = (state / "results_decoded.md").read_text(encoding="utf-8")
    assert combined.startswith("# Итоги слепого прослушивания: STT_listen_test")
    assert "## Итоги слепого прослушивания: 02_groups" in combined
    assert not (collection_root / "02_groups" / "results_decoded.md").exists()
    assert not any(collection_root.rglob("ratings.json"))


def test_analyze_default_writes_next_to_pack(tmp_path: Path) -> None:
    folder = make_groups_pack(tmp_path / "02_groups")
    written = analyze(folder)
    assert written == [folder / "results_decoded.md"] and written[0].is_file()


# ------------------------------------------------------------------------------------------ real pack (read-only)


def _snapshot(root: Path) -> dict[str, tuple[int, float]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime) for p in root.rglob("*")}


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="today's listening folder is not mounted")
def test_real_listening_folder_read_only(tmp_path: Path) -> None:
    before = _snapshot(REAL_ROOT)
    collection = discover(REAL_ROOT)
    assert collection.is_collection
    kinds = {p.rel_id: (p.kind, p.mode, len(p.groups)) for p in collection.packs}
    assert kinds == {"01_mix_separators_and_dsp": ("multitrack", "comparison", 9),
                     "02_reference_cleaning": ("groups", "comparison", 12),
                     "03_espeech_epss_steps": ("groups", "comparison", 16),
                     "04_detected_artifacts": ("clips", "single", 1)}
    packs = {p.rel_id: p for p in collection.packs}
    assert all(len(g.variants) == 6 and [r.label for r in g.references] == ["Оригинал"]
               for g in packs["01_mix_separators_and_dsp"].groups)
    assert all(len(g.variants) in (6, 7) and len(g.references) == 1 for g in packs["02_reference_cleaning"].groups)
    assert all(len(g.variants) == 4 and len(g.references) == 1 for g in packs["03_espeech_epss_steps"].groups)
    assert len(packs["04_detected_artifacts"].groups[0].variants) == 16
    assert all(g.caption for p in collection.packs if p.kind != "clips" for g in p.groups)

    # the page data holds no key data
    app = BlindListenApp(REAL_ROOT, state_root=tmp_path / "state", cache_root=tmp_path / "cache")
    views = json.dumps([app.pack_view(i) for i in range(len(collection.packs))], ensure_ascii=False)
    for pack in collection.packs:
        key = blind_decode.load_key(pack)
        secrets = {text for group in key.groups.values() for v in group.variants.values()
                   for text in (v.name, v.description) if len(text) > 4}
        leaked = [text for text in secrets if re.search(rf"(?<![\w]){re.escape(text)}(?![\w])", views)]
        assert secrets and not leaked, pack.rel_id

    # split one real scene into the temporary cache
    app.prepare_group(0, 0)
    assert len(list((tmp_path / "cache").rglob("*.m4a"))) == 7

    # synthetic ratings in a temporary state folder decode against every real key
    for pack in collection.packs:
        groups = {g.id: {"scores": {v.id: 1 + n % g.scale_max for n, v in enumerate(g.variants)}}
                  for g in pack.groups}
        folder = tmp_path / "state" / pack.rel_id
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "ratings.json", {"groups": groups})
    analyze(REAL_ROOT, tmp_path / "state")
    for pack in collection.packs:
        results = json.loads((tmp_path / "state" / pack.rel_id / "results_decoded.json").read_text(encoding="utf-8"))
        names = [r["name"] for g in results["groups"] for r in g["variants"]]
        assert names and not any(name.startswith("нет в ключе") for name in names), pack.rel_id
        assert results["progress"]["done"] == results["progress"]["total"]
    assert _snapshot(REAL_ROOT) == before


def test_duplicate_detection_in_manifest_api_and_cli(tmp_path: Path) -> None:
    src = tmp_path / "src"
    same_a = make_wav(src / "m1.wav", 0.4, 440)
    same_b = make_wav(src / "m2.wav", 0.4, 440)
    diff_c = make_wav(src / "m3.wav", 0.4, 660)
    group = ManifestGroup("g01", [ManifestVariant("m1", same_a), ManifestVariant("m2", same_b),
                                  ManifestVariant("m3", diff_c)])
    with pytest.raises(ValueError, match="Duplicate audio variants"):
        write_pack_manifest(tmp_path / "reject_pack", "Dup test", [group], seed=1)

    pack_dir = tmp_path / "dup_pack"
    write_pack_manifest(pack_dir, "Dup allowed", [group], seed=1, allow_duplicates=True)
    app = BlindListenApp(pack_dir, state_root=tmp_path / "state")
    view = app.pack_view(0)
    assert view["groups"][0]["duplicates"] and len(view["groups"][0]["duplicates"][0]) == 2
    report = blind_listen.check_duplicates(pack_dir)
    assert report["ok"] is False and report["packs"][0]["issues"][0]["exact"]
    assert blind_listen.main([str(pack_dir), "--check-duplicates"]) == 1

    clean_pack = make_groups_pack(tmp_path / "clean_pack")
    clean_app = BlindListenApp(clean_pack, state_root=tmp_path / "state_clean")
    assert clean_app.pack_view(0)["groups"][0]["duplicates"] == []
    assert blind_listen.main([str(clean_pack), "--check-duplicates"]) == 0



def test_help_prints_without_a_format_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        blind_listen.main(["--help"])
    assert exit_info.value.code == 0 and "100%" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ label mode

EMOTION_CONFIG: dict[str, Any] = {
    "primary_label": "Основная эмоция",
    "choices": [{"id": "anger", "label": "Злость", "key": "1"}, {"id": "joy", "label": "Радость", "key": "2"},
                {"id": "sad", "label": "Грусть", "key": "3"},
                {"id": "neutral", "label": "Нейтрально", "key": "4", "skip_intensity": True},
                {"id": "anger", "label": "дубль"}, {"label": "без id"}],
    "intensity_label": "Сила",
    "intensity_choices": [{"id": 1, "label": "слабо", "key": "q"}, {"id": 2, "label": "средне", "key": "w"},
                          {"id": 3, "label": "сильно", "key": "e"}],
    "delivery_tags": [{"id": "tense", "label": "Напряжённо"}, {"id": "shout", "label": "Крик"}],
    "allow_alt": True,
}
VERIFY_CONFIG: dict[str, Any] = {
    "primary_label": "Оценка утверждения",
    "choices": [{"id": "confirmed", "label": "Да, так и есть"}, {"id": "wrong_emotion", "label": "Не та эмоция"},
                {"id": "false_alarm", "label": "Ложная тревога: нейтрально"},
                {"id": "unclear", "label": "Не разобрать"}],
    "allow_unclear": False,
}
LABEL_SECRETS = ("SECRET_clip_source", "SECRET_bucket", "SECRET_show", "SECRET_model_x")


def make_label_pack(folder: Path, sources: Path, *, mode: str = "gold") -> Path:
    """A label pack written by write_label_manifest: 4 clips, one hidden repeat (gold) or claims + traps (verify)."""
    (sources / "v.mp4").parent.mkdir(parents=True, exist_ok=True)
    (sources / "v.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 200)  # served as bytes, never decoded
    items = []
    for number in range(4):
        audio = make_wav(sources / f"SECRET_clip_source_{number}.wav", 0.5, 300 + 50 * number)
        items.append(blind_listen.LabelItem(
            f"SECRET_clip_source_{number}", video=sources / "v.mp4" if number == 0 else None, audio=audio,
            hidden_text={"orig": f"line {number}", "ru": f"реплика {number}"} if number < 2 else None,
            target_window=(0.1, 0.4) if number == 0 else None, bucket=f"SECRET_bucket_{number % 2}",
            show="SECRET_show", claim=f"Утверждение модели: злость {number}" if mode == "verify" else None,
            models=["SECRET_model_x", {"name": "model_y"}] if mode == "verify" and number < 2 else [],
            is_trap=mode == "verify" and number >= 2))
    if mode == "gold":
        items.append(blind_listen.LabelItem("SECRET_clip_source_0_again", audio=items[0].audio,
                                            bucket="SECRET_bucket_0", show="SECRET_show",
                                            repeat_of="SECRET_clip_source_0"))
    config = EMOTION_CONFIG if mode == "gold" else VERIFY_CONFIG
    decode_mode: Any = mode
    blind_listen.write_label_manifest(folder, "Разметка эмоций", items, config, decode_mode=decode_mode, seed=5)
    return folder


def label_ids(folder: Path) -> dict[str, str]:
    """Source name → blind group id (read from the key, as only the test may)."""
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    return {entry["name"]: gid for gid, entry in key["items"].items()}


def test_label_manifest_discovery_and_config(tmp_path: Path) -> None:
    folder = make_label_pack(tmp_path / "label", tmp_path / "src")
    manifest_text = (folder / "blind_pack.json").read_text(encoding="utf-8")
    assert not any(secret in manifest_text for secret in LABEL_SECRETS)
    pack = discover(folder).packs[0]
    assert (pack.kind, pack.mode) == ("manifest", "label")
    assert [g.id for g in pack.groups] == ["c01", "c02", "c03", "c04", "c05"]
    assert [g.title for g in pack.groups] == [f"Клип {n}" for n in range(1, 6)]
    assert all(not g.variants and g.audio is not None for g in pack.groups)
    config = pack.label_config
    assert [c["id"] for c in config["choices"]] == ["anger", "joy", "sad", "neutral"]  # dup and id-less dropped
    assert config["choices"][3]["skip_intensity"] is True and config["choices"][0]["skip_intensity"] is False
    assert [c["id"] for c in config["intensity_choices"]] == [1, 2, 3]
    assert config["allow_alt"] is True and config["allow_unclear"] is True and config["hide_text_by_default"] is True
    ids = label_ids(folder)
    first = pack.group(ids["SECRET_clip_source_0"])
    assert first is not None and first.video is not None and first.target_window == {"start_s": 0.1, "end_s": 0.4}
    assert first.hidden_text == {"orig": "line 0", "ru": "реплика 0"}
    repeat = pack.group(ids["SECRET_clip_source_0_again"])
    assert repeat is not None and abs(pack.groups.index(repeat) - pack.groups.index(first)) > 1  # not adjacent


def test_label_manifest_validation(tmp_path: Path) -> None:
    folder = tmp_path / "label"
    make_wav(folder / "a.wav")
    make_wav(tmp_path / "outside.wav")
    base = {"schema": "blind_pack/1", "mode": "label", "label_config": {"choices": [{"id": "x", "label": "X"}]}}
    write_json(folder / "blind_pack.json", {**base, "groups": [
        {"id": "c01", "audio": "a.wav", "target_window": {"start_s": 3, "end_s": 1}, "hidden_text": {"orig": ""},
         "variants": []},
        {"id": "c02", "audio": "../outside.wav"},  # escapes the pack: no media → skipped
        {"id": "c01", "audio": "a.wav"},  # duplicate id
        {"id": "c03", "audio": "a.wav", "target_window": {"start_s": "nan", "end_s": 2}, "claim": "  "},
    ]})
    pack = discover(folder).packs[0]
    assert [g.id for g in pack.groups] == ["c01", "c03"]
    assert all(g.target_window is None and g.hidden_text is None and g.claim is None for g in pack.groups)
    assert pack.label_config["intensity_choices"] == [] and pack.label_config["allow_alt"] is False
    write_json(folder / "blind_pack.json", {**base, "label_config": {"choices": []},
                                            "groups": [{"id": "c01", "audio": "a.wav"}]})
    with pytest.raises(ValueError):
        discover(folder)  # a label pack without choices is not a pack
    with pytest.raises(ValueError, match="repeat_of"):
        blind_listen.write_label_manifest(tmp_path / "bad", "t", [blind_listen.LabelItem("a", audio=folder / "a.wav",
                                                                                         repeat_of="zzz")],
                                          EMOTION_CONFIG)


def test_label_state_cleaning_and_progress() -> None:
    config = blind_listen._label_config(EMOTION_CONFIG)
    assert config is not None
    group = blind_listen.Group("c01", "Клип 1", hidden_text={"orig": "x", "ru": "y"})
    clean = blind_listen.clean_label_state
    st = clean(config, group, {"core": "anger", "alt": "anger", "intensity": "2", "delivery": ["shout", "x", "tense"],
                               "text_shown": True, "note": "n", "listened": True, "plays": 3})
    assert (st["core"], st["alt"], st["intensity"]) == ("anger", None, None)  # alt == core dropped, "2" != 2
    assert st["delivery"] == ["tense", "shout"] and st["text_shown"] and st["plays"] == 3
    assert not blind_listen.label_complete(config, st)
    st = clean(config, group, {"core": "anger", "alt": "sad", "intensity": 2, "text_shown": False, "plays": 1,
                               "listened": False}, previous=st)
    assert (st["alt"], st["intensity"], st["text_shown"], st["plays"], st["listened"]) == ("sad", 2, True, 3, True)
    assert blind_listen.label_complete(config, st)
    st = clean(config, group, {"core": "neutral", "intensity": 3})
    assert st["intensity"] is None and blind_listen.label_complete(config, st)  # skip_intensity choice
    st = clean(config, group, {"core": "joy", "alt": "sad", "intensity": 1, "unclear": True, "delivery": ["tense"]})
    assert (st["core"], st["alt"], st["intensity"]) == (None, None, None)
    assert st["unclear"] is True and st["delivery"] == ["tense"]
    assert blind_listen.label_complete(config, st)
    for bad in ({"core": True}, {"core": "nope"}, {"unclear": "yes"}, None, {"plays": -4}, {"plays": True}):
        cleaned = clean(config, group, bad)
        assert cleaned["core"] is None and cleaned["plays"] == 0 and not blind_listen.label_complete(config, cleaned)
    no_text = blind_listen.Group("c02", "Клип 2")
    assert clean(config, no_text, {"text_shown": True})["text_shown"] is False
    verify = blind_listen._label_config(VERIFY_CONFIG)
    assert verify is not None
    assert clean(verify, group, {"unclear": True})["unclear"] is False  # allow_unclear: false
    assert blind_listen.label_complete(verify, clean(verify, group, {"core": "unclear", "intensity": 1}))
    no_alt = {**config, "allow_alt": False}
    assert clean(no_alt, group, {"core": "anger", "alt": "sad"})["alt"] is None


def test_label_pack_http_isolation_media_and_ratings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    make_label_pack(root / "01_gold", tmp_path / "src_gold")
    make_label_pack(root / "02_verify", tmp_path / "src_verify", mode="verify")
    make_groups_pack(root / "03_groups")
    touched: list[str] = []
    real_path_open = pathlib.Path.open
    real_read_text = pathlib.Path.read_text

    def guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "key.json":
            touched.append(str(self))
        return real_path_open(self, *args, **kwargs)

    def guarded_read_text(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "key.json":
            touched.append(str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", guarded_path_open)
    monkeypatch.setattr(pathlib.Path, "read_text", guarded_read_text)
    app = BlindListenApp(root, state_root=tmp_path / "state")
    srv = Server(app)
    try:
        summary = srv.get_json("/api/packs")
        assert [p["mode"] for p in summary["packs"]] == ["label", "label", "comparison"]
        bodies = [json.dumps(summary, ensure_ascii=False)]
        view = srv.get_json("/api/pack?pack=0")
        bodies.append(json.dumps(view, ensure_ascii=False))
        assert view["label_config"]["choices"][0]["id"] == "anger" and view["progress"] == {"done": 0, "total": 5}
        assert "label_config" not in srv.get_json("/api/pack?pack=2")  # old modes unchanged
        for group in view["groups"]:
            assert group["variants"] == [] and group["audio"]["url"].endswith("/audio/0")
            status, headers, body = srv.request(group["audio"]["url"], headers={"Range": "bytes=0-9"})
            assert status == 206 and len(body) == 10 and headers["Content-Type"] == "audio/wav"
            if group["video"]:
                status, headers, _ = srv.request(group["video"]["url"])
                assert status == 200 and headers["Content-Type"] == "video/mp4"
        with_video = next(g for g in view["groups"] if g["video"])
        assert with_video["target_window"] == {"start_s": 0.1, "end_s": 0.4}
        assert with_video["hidden_text"]["ru"] == "реплика 0" and with_video["claim"] is None
        assert srv.request("/media/0/0/v/0")[0] == 404  # no variants in label mode
        verify_view = srv.get_json("/api/pack?pack=1")
        bodies.append(json.dumps(verify_view, ensure_ascii=False))
        assert all(g["claim"].startswith("Утверждение модели") for g in verify_view["groups"])
        assert verify_view["label_config"]["intensity_choices"] == []

        gid = with_video["id"]
        status, _, body = srv.request("/api/ratings", {"pack": 0, "group": gid, "state": {
            "core": "joy", "intensity": 2, "text_shown": True, "plays": 2, "listened": True}})
        reply = json.loads(body)
        assert status == 200 and reply["progress"] == {"done": 1, "total": 5}
        assert reply["state"]["core"] == "joy" and reply["state"]["text_shown"] is True
        reply = json.loads(srv.request("/api/ratings", {"pack": 0, "group": gid, "state": {
            "core": "joy", "intensity": 2, "text_shown": False, "plays": 0}})[2])
        assert reply["state"]["text_shown"] is True and reply["state"]["plays"] == 2 and reply["state"]["listened"]
        bodies.append(json.dumps(srv.get_json("/api/ratings?pack=0"), ensure_ascii=False))
        assert touched == []
        for text in bodies:
            assert not any(secret in text for secret in LABEL_SECRETS)
        status, _, body = srv.request("/api/decode", {"pack": 0, "confirm": True})
        assert status == 200 and touched
        assert "SECRET_clip_source_0" in json.loads(body)["markdown"]
        assert (tmp_path / "state" / "01_gold" / "gold.json").is_file()
    finally:
        srv.close()


def test_decode_label_gold(tmp_path: Path) -> None:
    folder = make_label_pack(tmp_path / "label", tmp_path / "src")
    pack = discover(folder).packs[0]
    ids = label_ids(folder)
    src = {n: ids[f"SECRET_clip_source_{n}"] for n in range(4)}
    groups = {
        src[0]: {"core": "anger", "alt": "sad", "intensity": 2, "delivery": ["tense"], "text_shown": True,
                 "note": "злится"},
        ids["SECRET_clip_source_0_again"]: {"core": "sad", "alt": None, "intensity": 2},
        src[1]: {"core": "neutral", "unclear": False},
        src[2]: {"unclear": True, "core": None},
        src[3]: {"core": "joy"},  # no intensity yet: not complete
    }
    results = decode(pack, groups, tmp_path / "out")
    assert results["mode"] == "label" and results["decode_mode"] == "gold"
    assert results["progress"] == {"done": 4, "total": 5}
    cons = results["summary"]["self_consistency"]
    assert (cons["pairs"], cons["pairs_rated"], cons["judged"]) == (1, 1, 1)
    assert cons["exact_agree"] == 0 and cons["soft_agree"] == 1 and cons["soft_rate"] == 1.0
    assert cons["intensity_judged"] == 0
    overall = results["summary"]["overall"]
    assert overall["rated"] == 4 and overall["unclear"] == 1 and overall["text_shown_rate"] == 0.25
    by_bucket = results["summary"]["by_bucket"]
    assert set(by_bucket) == {"SECRET_bucket_0", "SECRET_bucket_1"}
    assert by_bucket["SECRET_bucket_0"]["n"] == 2 and by_bucket["SECRET_bucket_0"]["unclear"] == 1
    assert by_bucket["SECRET_bucket_1"]["rated"] == 1  # clip 3 has no intensity yet
    assert results["summary"]["by_show"]["SECRET_show"]["rated"] == 3
    assert results["summary"]["core_counts"] == {"anger": 1, "neutral": 1}
    gold = json.loads((tmp_path / "out" / "gold.json").read_text(encoding="utf-8"))
    assert gold["schema"] == "blind_listen.gold/1" and len(gold["items"]) == 4  # repeat folded into original
    first = next(item for item in gold["items"] if item["group"] == src[0])
    assert first["name"] == "SECRET_clip_source_0" and first["core"] == "anger" and first["text_shown"] is True
    assert [r["core"] for r in first["repeats"]] == ["sad"]
    md = (tmp_path / "out" / "results_decoded.md").read_text(encoding="utf-8")
    assert "Согласие с самим собой" in md and "Злость / Грусть, сила средне" in md and "злится" in md
    assert "По корзинам" in md and "По шоу" in md


def test_decode_label_verify(tmp_path: Path) -> None:
    folder = make_label_pack(tmp_path / "label", tmp_path / "src", mode="verify")
    pack = discover(folder).packs[0]
    ids = label_ids(folder)
    src = {n: ids[f"SECRET_clip_source_{n}"] for n in range(4)}
    results = decode(pack, {src[0]: {"core": "confirmed"}, src[1]: {"core": "false_alarm"},
                            src[2]: {"core": "confirmed"}, src[3]: {"core": "confirmed"}}, tmp_path)
    assert results["decode_mode"] == "verify" and not (tmp_path / "gold.json").exists()
    models = {m["name"]: m for m in results["summary"]["by_model"]}
    assert set(models) == {"SECRET_model_x", "model_y"}
    x = models["SECRET_model_x"]
    assert (x["n"], x["rated"], x["confirmed"], x["false_alarm"]) == (2, 2, 1, 1) and x["confirmed_rate"] == 0.5
    trap = results["summary"]["trap_check"]
    assert (trap["traps"], trap["confirmed"], trap["threshold"], trap["warn"]) == (2, 2, 1, True)
    md = (tmp_path / "results_decoded.md").read_text(encoding="utf-8")
    assert "Ловушки: подтверждено 2 из 2" in md and "| **SECRET_model_x** | 2 из 2 | 1 (50%)" in md
    results = decode(pack, {src[0]: {"core": "wrong_emotion"}, src[2]: {"core": "false_alarm"}}, tmp_path)
    trap = results["summary"]["trap_check"]
    assert not trap["warn"] and results["summary"]["by_model"][0]["not_rated"] == 1


def test_label_trap_threshold_two_of_five() -> None:
    def rows(confirmed: int) -> list[dict[str, Any]]:
        return [{"is_trap": True, "verdict": "confirmed" if n < confirmed else "false_alarm", "models": [],
                 "complete": True, "unclear": False, "text_shown": False, "group": f"c{n}"} for n in range(5)]

    assert blind_decode._verify_summary(rows(1))["trap_check"]["warn"] is False
    check = blind_decode._verify_summary(rows(2))["trap_check"]
    assert check["warn"] is True and check["threshold"] == 2


def test_label_key_modes() -> None:
    assert blind_decode.normalize_label_key({"schema": "blind_key/1"}).decode_mode == "gold"
    with pytest.raises(ValueError, match="decode_mode"):
        blind_decode.normalize_label_key({})  # not a blind_key/1 key: the mode must be explicit
    key = blind_decode.normalize_label_key({"decode_mode": "verify", "groups": [{"id": "c01", "models": ["m"]}]})
    assert key.decode_mode == "verify" and key.items == {"c01": {"id": "c01", "models": ["m"]}}
    with pytest.raises(ValueError):
        blind_decode.normalize_label_key({"decode_mode": "other"})


def test_page_script_is_valid_javascript(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    html = blind_listen.HTML_TEMPLATE.read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S)
    assert script is not None and "labelKeydown" in script.group(1)
    (tmp_path / "page.js").write_text(script.group(1), encoding="utf-8")
    assert subprocess.run([node, "--check", str(tmp_path / "page.js")], capture_output=True).returncode == 0


# ------------------------------------------------------------------------------------------ wave 2 hardening


def edit_key(folder: Path, change: Any) -> None:
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    change(key)
    write_json(folder / "key.json", key)


def test_label_media_extensions_and_private_files(tmp_path: Path) -> None:
    folder = tmp_path / "label"
    make_wav(folder / "a.wav")
    make_wav(folder / "c03" / "clip.wav")
    (folder / "v.mp4").write_bytes(b"0" * 64)
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    write_json(folder / "key.json", {"schema": "blind_key/1", "decode_mode": "gold", "items": {}})
    write_json(folder / "gold.json", {})
    base = {"schema": "blind_pack/1", "mode": "label", "label_config": {"choices": [{"id": "x", "label": "X"}]}}
    write_json(folder / "blind_pack.json", {**base, "groups": [
        {"id": "c01", "audio": "key.json"},  # private key: never a clip
        {"id": "c02", "video": "gold.json", "audio": "ratings.json"},
        {"id": "c03", "video": "c03/clip.wav", "audio": "notes.txt"},  # wav is not a video, txt not audio
        {"id": "c04", "video": "v.mp4", "audio": "a.wav"},
        {"id": "c05", "audio": "blind_pack.json"},
    ]})
    pack = discover(folder).packs[0]
    assert [g.id for g in pack.groups] == ["c04"]
    assert pack.groups[0].video is not None and pack.groups[0].audio is not None
    # the private-name check holds even for a name with an allowed media extension set
    for name in blind_listen.PRIVATE_PACK_FILES:
        assert blind_listen._label_media(folder, name, frozenset({".json", ".md"})) is None
    assert blind_listen._label_media(folder, "a.wav", blind_listen.LABEL_AUDIO_EXTS) is not None
    assert blind_listen._label_media(folder, "a.wav", blind_listen.LABEL_VIDEO_EXTS) is None


def trap_rows(verdicts: list[str]) -> list[dict[str, Any]]:
    return [{"is_trap": True, "verdict": v, "models": [], "complete": v != "not_rated", "unclear": v == "unclear",
             "text_shown": False, "group": f"t{n}"} for n, v in enumerate(verdicts)]


def test_label_trap_check_statuses() -> None:
    check = blind_decode.trap_check
    passed = check(trap_rows(["confirmed", "false_alarm", "false_alarm", "wrong_emotion", "false_alarm"]))
    assert (passed["status"], passed["decisive"], passed["traps"], passed["warn"]) == ("pass", 5, 5, False)
    warned = check(trap_rows(["confirmed", "confirmed", "not_rated", "not_rated", "not_rated"]))
    assert warned["status"] == "warning" and warned["threshold"] == 2 and warned["warn"] is True
    nothing = check(trap_rows(["not_rated"] * 5))
    assert nothing["status"] == "insufficient_evidence" and nothing["decisive"] == 0
    unclear = check(trap_rows(["unclear"] * 4 + ["false_alarm"]))
    assert unclear["status"] == "insufficient_evidence" and (unclear["decisive"], unclear["rated"]) == (1, 5)
    edge = check(trap_rows(["false_alarm", "false_alarm", "false_alarm", "unclear", "not_rated"]))
    assert edge["status"] == "pass" and edge["decisive_needed"] == 3  # ceil(0.5 * 5)
    assert check([])["status"] == "insufficient_evidence"
    md = blind_decode.render_markdown({"mode": "label", "decode_mode": "verify", "title": "t", "pack": "p",
                                       "progress": {"done": 0, "total": 5}, "groups": [],
                                       "summary": {"trap_check": unclear, "by_model": []}})
    assert "недостаточно данных" in md and "решительных ответов 1 из 5" in md


def test_label_key_strict_validation(tmp_path: Path) -> None:
    folder = make_label_pack(tmp_path / "label", tmp_path / "src")
    pack = discover(folder).packs[0]
    ids = label_ids(folder)
    original, repeat = ids["SECRET_clip_source_0"], ids["SECRET_clip_source_0_again"]
    other = ids["SECRET_clip_source_1"]
    blind_decode.load_label_key(pack)  # the written key is valid
    edit_key(folder, lambda k: k["items"].pop(other))
    with pytest.raises(ValueError, match=f"нет в ключе: {other}"):
        decode(pack, {}, tmp_path / "out")
    assert not (tmp_path / "out" / "results_decoded.json").exists()
    make_label_pack(folder, tmp_path / "src")
    ids = label_ids(folder)
    original, repeat = ids["SECRET_clip_source_0"], ids["SECRET_clip_source_0_again"]
    cases = {"неизвестный клип": "c99", "сам клип": repeat}
    for message, target in cases.items():
        edit_key(folder, lambda k, t=target: k["items"][repeat].__setitem__("repeat_of", t))
        with pytest.raises(ValueError, match=message):
            blind_decode.load_label_key(pack)
    edit_key(folder, lambda k: (k["items"][repeat].__setitem__("repeat_of", original),
                                k["items"][original].__setitem__("repeat_of", repeat)))
    with pytest.raises(ValueError, match="цепочка или цикл"):
        blind_decode.load_label_key(pack)
    verify = make_label_pack(tmp_path / "verify", tmp_path / "src_v", mode="verify")
    vpack = discover(verify).packs[0]
    claim = label_ids(verify)["SECRET_clip_source_0"]
    edit_key(verify, lambda k: k["items"][claim].__setitem__("models", []))
    with pytest.raises(ValueError, match="нет models"):
        blind_decode.load_label_key(vpack)
    # missing ratings are fine: an unrated pack decodes
    make_label_pack(verify, tmp_path / "src_v", mode="verify")
    assert decode(vpack, {}, tmp_path / "vout")["summary"]["trap_check"]["status"] == "insufficient_evidence"


def test_label_ratings_sanitized_before_progress_and_decode(tmp_path: Path) -> None:
    verify = make_label_pack(tmp_path / "verify", tmp_path / "src_v", mode="verify")
    vpack = discover(verify).packs[0]
    ids = label_ids(verify)
    claim, trap = ids["SECRET_clip_source_0"], ids["SECRET_clip_source_2"]
    bad = {claim: {"unclear": True}, trap: {"unclear": True, "core": "confirmed"}}  # allow_unclear: false
    assert blind_listen.pack_progress(vpack, {"groups": bad}) == {"done": 1, "total": 4}
    results = decode(vpack, bad, tmp_path / "vout")
    rows = {r["group"]: r for r in results["groups"]}
    assert rows[claim]["verdict"] == "not_rated" and rows[claim]["unclear"] is False
    assert rows[trap]["verdict"] == "confirmed"  # the invalid unclear flag does not hide the confirmation
    assert results["progress"] == {"done": 1, "total": 4}
    gold = make_label_pack(tmp_path / "gold", tmp_path / "src_g")
    gpack = discover(gold).packs[0]
    gids = label_ids(gold)
    groups = {gids["SECRET_clip_source_0"]: {"core": "anger", "alt": "anger", "intensity": 2},
              gids["SECRET_clip_source_1"]: {"core": "nope", "unclear": "yes"}}
    assert blind_listen.pack_progress(gpack, {"groups": groups}) == {"done": 1, "total": 5}
    rows = {r["group"]: r for r in decode(gpack, groups, tmp_path / "gout")["groups"]}
    assert rows[gids["SECRET_clip_source_0"]]["alt"] is None  # alt == core dropped
    assert rows[gids["SECRET_clip_source_1"]]["core"] is None and not rows[gids["SECRET_clip_source_1"]]["complete"]


def test_gold_meta_flat_and_no_text_repeat_agreement(tmp_path: Path) -> None:
    folder = make_label_pack(tmp_path / "label", tmp_path / "src")
    pack = discover(folder).packs[0]
    ids = label_ids(folder)
    original, repeat = ids["SECRET_clip_source_0"], ids["SECRET_clip_source_0_again"]
    edit_key(folder, lambda k: k["items"][original].__setitem__("meta", {"acoustics": "clean", "speaker": "s1"}))
    groups = {original: {"core": "anger", "intensity": 2}, repeat: {"core": "anger", "intensity": 2}}
    results = decode(pack, groups, tmp_path / "out")
    cons = results["summary"]["self_consistency"]
    assert (cons["judged"], cons["exact_agree"]) == (1, 1)
    assert (cons["no_text"]["judged"], cons["no_text"]["exact_agree"]) == (1, 1)
    assert "unclear" in cons["unclear_policy"]
    gold = json.loads((tmp_path / "out" / "gold.json").read_text(encoding="utf-8"))
    item = next(i for i in gold["items"] if i["group"] == original)
    assert item["meta"]["acoustics"] == "clean" and item["meta"]["speaker"] == "s1" and "meta" not in item["meta"]
    assert gold["self_consistency"]["no_text"]["judged"] == 1
    md = (tmp_path / "out" / "results_decoded.md").read_text(encoding="utf-8")
    assert "Без открытого текста" in md and "Правило для «не разобрать»" in md
    # text opened on one side: counted overall, left out of the no-text agreement
    groups[original]["text_shown"] = True
    cons = decode(pack, groups, tmp_path / "out2")["summary"]["self_consistency"]
    assert cons["judged"] == 1 and cons["no_text"]["judged"] == 0 and cons["no_text"]["pairs"] == 0


def page_script() -> str:
    html = blind_listen.HTML_TEMPLATE.read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S)
    assert script is not None
    return script.group(1)


def js_function(script: str, name: str) -> str:
    start = script.index(f"function {name}(")
    end = script.index("\n}\n", start)
    return script[start:end]


def test_page_label_hotkeys_question_mark_and_shift_guard() -> None:
    body = js_function(page_script(), "labelKeydown")
    question = body.index('e.key === "?"')
    assert question < body.index("choiceKey(") and question < body.index("intensityKey(")
    shift_guard = body.index("if (!e.shiftKey)")
    assert shift_guard < body.index("choiceKey(") and shift_guard < body.index("intensityKey(")


def test_page_save_queue_keyed_by_pack_and_decode_drains() -> None:
    script = page_script()
    assert "function saveKey(pack, groupId)" in script
    save_now = js_function(script, "saveNow")
    assert "saveKey(pack, group.id)" in save_now and "S.inflightState[key]" in save_now
    assert "groupState(group, pack)" in save_now and "pack.index" in save_now
    assert not re.search(r"S\.(pending|inflight|saveTimers)\[group\.id\]", script)  # no pack-less keys left
    flush = js_function(script, "flushSaves")
    assert "S.inflightState" in flush and "sendBeacon" in flush and "=== true" in flush
    assert flush.index("if (sent") > flush.index("sendBeacon")
    assert 'addEventListener("pagehide", flushSaves)' in script
    drain = js_function(script, "drainSaves")
    assert "S.inflight" in drain and "S.pending" in drain and "throw new Error" in drain
    decode_handler = script[script.index('$("#doDec").onclick'):]
    decode_handler = decode_handler[:decode_handler.index("\n  };")]
    assert decode_handler.index("btn.disabled = true") < decode_handler.index("await drainSaves(pack)")
    assert decode_handler.index("await drainSaves(pack)") < decode_handler.index('api("/api/decode"')
    assert "return;" in decode_handler[:decode_handler.index('api("/api/decode"')]  # a failed write aborts


def test_page_playback_sync_and_errors() -> None:
    script = page_script()
    assert "const LABEL_SYNC_S = 0.05;" in script and "> 0.12" not in script.split("class LabelPlayer")[1]
    assert "this.video.muted = !!group.audio;" in script  # video alone keeps its own sound
    assert ".play().catch(() => {})" not in script  # no silently swallowed playback failures
    assert "function setPlaybackError" in script and script.count("watchMediaErrors(") >= 5
