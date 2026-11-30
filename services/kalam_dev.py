"""Application de développement Kalam Tchad (port 5080).

Indépendante de services.arabic_api (port 5050) : on peut la lancer, l'arrêter
et la tester sans toucher à l'API de production.

    uvicorn services.kalam_dev:app --host 127.0.0.1 --port 5080

Pour Media Studio (conteneur Docker), écouter aussi sur la passerelle Docker
(--host 0.0.0.0) avec KALAM_TOKEN défini : seuls les appels locaux s'en passent.
"""
import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from services.kalam_studio.lexicon import Lexicon
from services.kalam_studio.pipeline import BedrockEnricher, WhisperTranscriber
from services.kalam_studio.router import router
from services.kalam_studio.service import KalamService

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def build_service() -> KalamService:
    data = Path(os.getenv("KALAM_DATA", ROOT / "data/kalam-studio"))
    lexicon = Lexicon(ROOT / "data/02-vocabulaire/PHONETIQUE_COMPLET.jsonl", data / "lexique_bible.json")
    studio_root = os.getenv("MEDIA_STUDIO_DATA", str(Path.home() / "media-studio/data"))
    return KalamService(data, WhisperTranscriber(), BedrockEnricher(lexicon), Path(studio_root))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "kalam"):
        app.state.kalam = build_service()
        app.state.kalam.start()
    yield


app = FastAPI(title="Kalam Tchad", lifespan=lifespan)
LOCAL = {"127.0.0.1", "::1", "testclient"}


@app.middleware("http")
async def require_token(request: Request, call_next):
    """Hors du serveur (ex. conteneur Media Studio), exiger le jeton KALAM_TOKEN."""
    token = os.getenv("KALAM_TOKEN", "")
    client = request.client.host if request.client else ""
    if client not in LOCAL:
        given = request.headers.get("x-kalam-token", "")
        if not token or not hmac.compare_digest(given, token):
            return JSONResponse({"detail": "Jeton Kalam requis"}, status_code=401)
    return await call_next(request)

origins = [o for o in os.getenv("KALAM_CORS", "http://127.0.0.1:8090,http://localhost:8090").split(",") if o]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "PATCH"],
                   allow_headers=["Content-Type"])
app.include_router(router)
