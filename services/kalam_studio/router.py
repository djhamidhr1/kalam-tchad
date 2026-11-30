"""Routes HTTP de Kalam Studio (page Web, révision, exports, API Media Studio)."""
import re
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from services.kalam_studio.exports import FIELDS, caption_rows, to_jsonl, to_srt
from services.kalam_studio.store import SORTS, STATUSES

STATIC = Path(__file__).resolve().parents[1] / "static"
router = APIRouter()
api = APIRouter(prefix="/api/kalam")
ID = r"^[a-f0-9]{16}$"
MAX_UPLOAD = 700 * 1024 * 1024


def svc(request: Request):
    return request.app.state.kalam


def need_media(request: Request, media_id: str) -> dict:
    item = svc(request).store.get_media(media_id) if re.match(ID, media_id) else None
    if not item:
        raise HTTPException(404, "Média introuvable")
    return item


def public(item: dict) -> dict:
    hidden = ("original_path", "audio_path")
    return {k: v for k, v in item.items() if k not in hidden}


def safe_name(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", title)[:60].strip("-") or "kalam"


class UrlImport(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    url: str = Field(min_length=8, max_length=2000)
    title: str = Field(default="", max_length=200)
    clip_start: float = Field(default=0, ge=0)
    clip_end: float | None = Field(default=None, gt=0)
    auto: bool = True


class StudioImport(BaseModel):
    path: str = Field(min_length=2, max_length=1000)
    title: str = Field(default="", max_length=200)
    clip_start: float = Field(default=0, ge=0)
    clip_end: float | None = Field(default=None, gt=0)
    auto: bool = True


class SegmentPatch(BaseModel):
    phonetic: str | None = Field(default=None, max_length=4000)
    french: str | None = Field(default=None, max_length=4000)
    explanation: str | None = Field(default=None, max_length=4000)
    status: str | None = Field(default=None, pattern="^(a_relire|valide)$")


@router.get("/", include_in_schema=False)
@router.get("/kalam", include_in_schema=False)
def page():
    return FileResponse(STATIC / "kalam.html", headers={"Cache-Control": "no-cache"})


@api.get("/health")
def health(request: Request):
    s = svc(request)
    return {"status": "ok", "queue": s.jobs.qsize(), "whisper": getattr(s.transcriber, "model_name", "?"),
            "whisper_loaded": getattr(s.transcriber, "model", None) is not None}


# --- import ---------------------------------------------------------------
def started(request, item, auto):
    if auto:
        svc(request).enqueue(item["id"])
    return public(svc(request).store.get_media(item["id"]))


@api.post("/media/upload")
async def upload(request: Request, filename: str = Query("audio", max_length=200),
                 title: str = Query("", max_length=200), source: str = Query("fichier", pattern="^(fichier|micro)$"),
                 clip_start: float = Query(0, ge=0), clip_end: float | None = Query(None, gt=0),
                 auto: bool = True):
    tmp_dir = svc(request).data_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=tmp_dir, delete=False)
    size = 0
    try:
        with tmp:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Fichier limité à 700 Mo")
                tmp.write(chunk)
        item = await run_in_threadpool(svc(request).import_file, Path(tmp.name), filename, title,
                                       source, clip_start, clip_end)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return await run_in_threadpool(started, request, item, auto)


@api.post("/media/url")
def import_url(request: Request, body: UrlImport):
    try:
        item = svc(request).import_url(body.url, body.title, body.clip_start, body.clip_end)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return started(request, item, body.auto)


@api.get("/media")
def list_media(request: Request):
    return [public(m) for m in svc(request).store.list_media()]


@api.get("/media/{media_id}")
def get_media(request: Request, media_id: str):
    item = need_media(request, media_id)
    return {**public(item), "segments": svc(request).store.segments(media_id)}


class MediaPatch(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=200)


@api.patch("/media/{media_id}")
def rename_media(request: Request, media_id: str, body: MediaPatch):
    need_media(request, media_id)
    svc(request).store.update_media(media_id, title=body.title)
    return public(svc(request).store.get_media(media_id))


@api.delete("/media/{media_id}")
def delete_media(request: Request, media_id: str):
    need_media(request, media_id)
    svc(request).delete(media_id)
    return {"ok": True}


@api.get("/media/{media_id}/audio")
def media_audio(request: Request, media_id: str):
    item = need_media(request, media_id)
    if not item["audio_path"] or not Path(item["audio_path"]).exists():
        raise HTTPException(404, "Audio indisponible")
    return FileResponse(item["audio_path"], media_type="audio/mp4")


@api.get("/media/{media_id}/original")
def media_original(request: Request, media_id: str):
    item = need_media(request, media_id)
    path = Path(item["original_path"] or "")
    if not path.is_file():
        raise HTTPException(404, "Original indisponible")
    return FileResponse(path, filename=safe_name(item["title"]) + path.suffix)


@api.post("/media/{media_id}/transcribe")
def transcribe(request: Request, media_id: str):
    need_media(request, media_id)
    svc(request).enqueue(media_id, "process")
    return public(svc(request).store.get_media(media_id))


@api.post("/media/{media_id}/translate")
def retranslate(request: Request, media_id: str):
    need_media(request, media_id)
    svc(request).enqueue(media_id, "translate")
    return public(svc(request).store.get_media(media_id))


# --- segments -------------------------------------------------------------
@api.get("/segments")
def search(request: Request, q: str = Query("", max_length=200), status: str = Query(""),
           media_id: str = Query(""), sort: str = Query("chrono"),
           limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    if status and status not in STATUSES:
        raise HTTPException(422, "Statut inconnu")
    if sort not in SORTS:
        raise HTTPException(422, "Tri inconnu")
    total, rows = svc(request).store.search(q.strip(), status, media_id, sort, limit, offset)
    return {"total": total, "items": rows}


@api.patch("/segments/{segment_id}")
def patch_segment(request: Request, segment_id: str, body: SegmentPatch):
    store = svc(request).store
    if not re.match(ID, segment_id) or not store.get_segment(segment_id):
        raise HTTPException(404, "Segment introuvable")
    return store.update_segment(segment_id, body.model_dump(exclude_none=True))


# --- exports --------------------------------------------------------------
def check_field(field: str):
    if field not in FIELDS:
        raise HTTPException(422, "Champ : phonetic, french, arabic ou explanation")


@api.get("/media/{media_id}/export.srt")
def export_srt(request: Request, media_id: str, field: str = "phonetic", validated: bool = False):
    check_field(field)
    item = need_media(request, media_id)
    rows = caption_rows(svc(request).store.segments(media_id), field, 0, validated)
    name = f"{safe_name(item['title'])}-{field}.srt"
    return PlainTextResponse(to_srt(rows), media_type="application/x-subrip; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})


@api.get("/media/{media_id}/export.jsonl")
def export_media_jsonl(request: Request, media_id: str):
    item = need_media(request, media_id)
    body = to_jsonl(svc(request).store.segments(media_id), {media_id: item["title"]})
    return Response(body, media_type="application/x-ndjson; charset=utf-8", headers={
        "Content-Disposition": f'attachment; filename="{safe_name(item["title"])}.jsonl"'})


@api.get("/segments/export.jsonl")
def export_all_jsonl(request: Request, status: str = ""):
    if status and status not in STATUSES:
        raise HTTPException(422, "Statut inconnu")
    body = to_jsonl(svc(request).store.all_segments(status))
    return Response(body, media_type="application/x-ndjson; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="kalam-segments.jsonl"'})


# --- API v1 pour Media Studio ---------------------------------------------
v1 = APIRouter(prefix="/api/kalam/v1")


@v1.post("/media-studio/import")
def studio_import(request: Request, body: StudioImport):
    """Media Studio envoie le chemin /data/... d'un média de sa bibliothèque."""
    try:
        item = svc(request).import_media_studio(body.path, body.title, body.clip_start, body.clip_end)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return started(request, item, body.auto)


@v1.get("/media")
def studio_lookup(request: Request, source_path: str = Query("", max_length=1000)):
    items = svc(request).store.list_media(1000)
    if source_path:
        items = [m for m in items if m["source_path"] == source_path]
    return [public(m) for m in items]


@v1.get("/media/{media_id}/captions")
def studio_captions(request: Request, media_id: str, field: str = "phonetic",
                    validated: bool = False, absolute: bool = True, format: str = "json"):
    """Piste {mode, segments:[{start,end,text}]} compatible Montage → Sous-titres.

    absolute=true ajoute le début de l'extrait pour retrouver les temps de la source.
    """
    check_field(field)
    item = need_media(request, media_id)
    offset = item["clip_start"] if absolute else 0
    rows = caption_rows(svc(request).store.segments(media_id), field, offset, validated)
    if format == "srt":
        return PlainTextResponse(to_srt(rows), media_type="application/x-subrip; charset=utf-8")
    return {"mode": "kalam", "language": "shu", "field": field, "media_id": media_id,
            "status": item["status"], "validated_only": validated, "offset": offset,
            "segments": rows}


router.include_router(api)
router.include_router(v1)
