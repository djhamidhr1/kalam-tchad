"""Tests Kalam Studio : import, révision, recherche, exports et API Media Studio.

Whisper et Bedrock sont remplacés par des doublures ; ffmpeg doit être installé.
"""
import json
import shutil
import subprocess

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.kalam_studio.exports import timestamp, to_srt
from services.kalam_studio.lexicon import normalize_arabic
from services.kalam_studio.router import router
from services.kalam_studio.service import KalamService

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg requis")


class FakeTranscriber:
    model_name, model = "fake", None

    def transcribe(self, path, progress=lambda _: None):
        progress(1.0)
        return [{"start": 0.0, "end": 1.2, "arabic": "السلام عليكم"},
                {"start": 1.4, "end": 2.6, "arabic": "كيف حالك"}]


class FakeEnricher:
    def __init__(self):
        self.fail = False

    def enrich_batch(self, batch):
        if self.fail:
            raise RuntimeError("Bedrock en panne")
        table = {"السلام عليكم": ("salaam aleekum", "Bonjour", "Salutation."),
                 "كيف حالك": ("kikkeef", "Comment vas-tu ?", "Question.")}
        return [dict(zip(("phonetic", "french", "explanation"), table[s["arabic"]])) for s in batch]


def make_wav(path, seconds=3):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    str(path)], check=True)
    return path


@pytest.fixture()
def env(tmp_path):
    studio = tmp_path / "studio"
    (studio / "downloads").mkdir(parents=True)
    make_wav(studio / "downloads/clip.wav", 6)
    service = KalamService(tmp_path / "kalam", FakeTranscriber(), FakeEnricher(), studio)
    service.sync = True
    app = FastAPI()
    app.state.kalam = service
    app.include_router(router)
    return TestClient(app), service, tmp_path


def upload(client, tmp_path, **params):
    wav = make_wav(tmp_path / "in.wav")
    query = {"filename": "in.wav", "title": "Test", **params}
    res = client.post("/api/kalam/media/upload", params=query, content=wav.read_bytes())
    assert res.status_code == 200, res.text
    return res.json()


def test_page_is_served(env):
    client, _, _ = env
    res = client.get("/")
    assert res.status_code == 200 and "Kalam" in res.text


def test_upload_transcribes_and_keeps_original(env):
    client, service, tmp_path = env
    item = upload(client, tmp_path)
    assert item["status"] == "pret" and item["segment_count"] == 2
    media = client.get(f"/api/kalam/media/{item['id']}").json()
    assert [s["phonetic"] for s in media["segments"]] == ["salaam aleekum", "kikkeef"]
    assert client.get(f"/api/kalam/media/{item['id']}/audio").status_code == 200
    assert client.get(f"/api/kalam/media/{item['id']}/original").content[:4] == b"RIFF"
    assert "original_path" not in media


def test_corrections_keep_auto_values_and_survive_retranslation(env):
    client, service, tmp_path = env
    item = upload(client, tmp_path)
    seg = client.get(f"/api/kalam/media/{item['id']}").json()["segments"][0]
    res = client.patch(f"/api/kalam/segments/{seg['id']}",
                       json={"phonetic": "assalaamu aleekum", "status": "valide"})
    assert res.json()["phonetic"] == "assalaamu aleekum"
    assert res.json()["auto_phonetic"] == "salaam aleekum"
    client.post(f"/api/kalam/media/{item['id']}/translate")
    again = client.get(f"/api/kalam/media/{item['id']}").json()["segments"]
    assert again[0]["phonetic"] == "assalaamu aleekum" and again[0]["status"] == "valide"
    assert client.patch(f"/api/kalam/segments/{seg['id']}", json={"status": "faux"}).status_code == 422


def test_enrichment_failure_keeps_arabic_and_reports(env):
    client, service, tmp_path = env
    service.enricher.fail = True
    item = upload(client, tmp_path)
    media = client.get(f"/api/kalam/media/{item['id']}").json()
    assert media["status"] == "pret" and "Retraduire" in media["error"]
    assert media["segments"][0]["arabic"] == "السلام عليكم" and media["segments"][0]["phonetic"] == ""


def test_search_filters_and_sorts(env):
    client, _, tmp_path = env
    item = upload(client, tmp_path)
    seg = client.get(f"/api/kalam/media/{item['id']}").json()["segments"][1]
    client.patch(f"/api/kalam/segments/{seg['id']}", json={"status": "valide"})
    assert client.get("/api/kalam/segments", params={"q": "bonjour"}).json()["total"] == 1
    assert client.get("/api/kalam/segments", params={"status": "valide"}).json()["items"][0]["id"] == seg["id"]
    rows = client.get("/api/kalam/segments", params={"sort": "phonetic"}).json()["items"]
    assert [r["phonetic"] for r in rows] == ["kikkeef", "salaam aleekum"]
    assert client.get("/api/kalam/segments", params={"sort": "x"}).status_code == 422


def test_exports_srt_and_jsonl(env):
    client, _, tmp_path = env
    item = upload(client, tmp_path)
    srt = client.get(f"/api/kalam/media/{item['id']}/export.srt", params={"field": "french"}).text
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,200\nBonjour")
    lines = client.get(f"/api/kalam/media/{item['id']}/export.jsonl").text.strip().splitlines()
    row = json.loads(lines[0])
    assert row["language"] == "shu" and row["auto_phonetic"] == "salaam aleekum"
    assert client.get("/api/kalam/segments/export.jsonl").text.count("\n") == 2


def test_media_studio_import_clip_and_absolute_captions(env):
    client, _, _ = env
    res = client.post("/api/kalam/v1/media-studio/import",
                      json={"path": "/data/downloads/clip.wav", "clip_start": 2, "clip_end": 5})
    assert res.status_code == 200, res.text
    item = res.json()
    assert 2.9 < item["duration"] < 3.1
    track = client.get(f"/api/kalam/v1/media/{item['id']}/captions", params={"field": "phonetic"}).json()
    assert track["segments"][0] == {"start": 2.0, "end": 3.2, "text": "salaam aleekum"}
    relative = client.get(f"/api/kalam/v1/media/{item['id']}/captions", params={"absolute": False}).json()
    assert relative["segments"][0]["start"] == 0.0
    only = client.get(f"/api/kalam/v1/media/{item['id']}/captions", params={"validated": True}).json()
    assert only["segments"] == []
    found = client.get("/api/kalam/v1/media", params={"source_path": "/data/downloads/clip.wav"}).json()
    assert found[0]["id"] == item["id"]


def test_media_studio_import_rejects_escape(env):
    client, _, _ = env
    res = client.post("/api/kalam/v1/media-studio/import", json={"path": "/data/../../etc/passwd"})
    assert res.status_code == 422


def test_url_import_rejects_private_hosts(env):
    client, _, _ = env
    for url in ("http://127.0.0.1/x.mp4", "file:///etc/passwd", "http://192.168.1.10/a"):
        assert client.post("/api/kalam/media/url", json={"url": url}).status_code == 422


def test_invalid_upload_is_reported(env):
    client, _, _ = env
    res = client.post("/api/kalam/media/upload", params={"filename": "x.mp3"}, content=b"pas un son")
    assert res.status_code == 422
    assert client.get("/api/kalam/media").json()[0]["status"] == "erreur"


def test_rename_media(env):
    client, _, tmp_path = env
    item = upload(client, tmp_path)
    res = client.patch(f"/api/kalam/media/{item['id']}", json={"title": "  Discours à N'Djaména  "})
    assert res.status_code == 200 and res.json()["title"] == "Discours à N'Djaména"
    assert client.patch(f"/api/kalam/media/{item['id']}", json={"title": " "}).status_code == 422


def test_helpers():
    assert timestamp(3723.4567) == "01:02:03,457"
    assert to_srt([]) == ""
    assert normalize_arabic("أَنَا") == "انا"
