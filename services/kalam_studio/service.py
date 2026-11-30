"""Orchestration : import des médias, file de transcription, enrichissement."""
import logging
import os
import queue
import re
import shutil
import threading
from pathlib import Path

from services.kalam_studio import media as media_tools
from services.kalam_studio.store import KalamStore

logger = logging.getLogger(__name__)
PENDING = ("en_file", "transcription", "traduction")


class KalamService:
    def __init__(self, data_dir: Path, transcriber, enricher, media_studio_root: Path | None = None):
        self.data_dir = Path(data_dir)
        self.media_dir = self.data_dir / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.store = KalamStore(self.data_dir / "kalam.sqlite3")
        self.transcriber, self.enricher = transcriber, enricher
        self.media_studio_root = Path(media_studio_root).resolve() if media_studio_root else None
        self.jobs: queue.Queue = queue.Queue()
        self.sync = False  # tests : traitement immédiat
        self._thread = None

    # --- cycle de vie -----------------------------------------------------
    def start(self):
        for media_id in self.store.media_by_status(*PENDING):
            self.store.update_media(media_id, status="en_file", progress=0)
            self.jobs.put(("process", media_id))
        self._thread = threading.Thread(target=self._worker, name="kalam-worker", daemon=True)
        self._thread.start()

    def _worker(self):
        while True:
            kind, media_id = self.jobs.get()
            try:
                (self.process if kind == "process" else self.translate)(media_id)
            except Exception:
                logger.exception("Traitement échoué pour %s", media_id)
                self.store.update_media(media_id, status="erreur", error="Traitement interrompu.")
            finally:
                self.jobs.task_done()

    def enqueue(self, media_id: str, kind: str = "process"):
        self.store.update_media(media_id, status="en_file", progress=0, error="")
        if self.sync:
            (self.process if kind == "process" else self.translate)(media_id)
        else:
            self.jobs.put((kind, media_id))

    # --- imports ----------------------------------------------------------
    def _folder(self, media_id: str) -> Path:
        folder = self.media_dir / media_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _finish_import(self, item: dict, original: Path, clip_start=0.0, clip_end=None):
        """Mesure, crée la copie audio et met le média en file si demandé."""
        try:
            duration, has_video = media_tools.probe(original)
            if clip_end is not None and clip_end <= clip_start:
                raise ValueError("La fin de l'extrait doit suivre son début.")
            if duration and clip_start >= duration:
                raise ValueError("Le début de l'extrait dépasse la durée du média.")
            audio = original.parent / "audio.m4a"
            media_tools.extract_audio(original, audio, clip_start, clip_end)
            length, _ = media_tools.probe(audio)
            self.store.update_media(item["id"], original_path=str(original), audio_path=str(audio),
                                    duration=round(length, 3), kind="video" if has_video else "audio")
        except ValueError as exc:
            self.store.update_media(item["id"], status="erreur", error=str(exc))
            raise
        return self.store.get_media(item["id"])

    def import_file(self, uploaded: Path, filename: str, title: str, source: str,
                    clip_start=0.0, clip_end=None):
        """Déplace un fichier reçu dans le dossier du média et prépare l'audio."""
        if not uploaded.exists() or uploaded.stat().st_size == 0:
            raise ValueError("Fichier vide.")
        suffix = re.sub(r"[^a-z0-9.]", "", Path(filename or "audio").suffix.lower())[:8] or ".bin"
        item = self.store.create_media(title=title or filename or "Enregistrement", source=source,
                                       original_name=filename or "", original_path="",
                                       clip_start=clip_start, clip_end=clip_end)
        original = self._folder(item["id"]) / f"original{suffix}"
        shutil.move(str(uploaded), original)
        return self._finish_import(item, original, clip_start, clip_end)

    def import_url(self, url: str, title: str = "", clip_start=0.0, clip_end=None):
        media_tools.check_public_url(url)
        item = self.store.create_media(title=title or url, source="lien", source_url=url,
                                       original_path="", clip_start=clip_start, clip_end=clip_end)
        try:
            original, found_title = media_tools.download(url, self._folder(item["id"]))
        except ValueError as exc:
            self.store.update_media(item["id"], status="erreur", error=str(exc))
            raise
        if not title:
            self.store.update_media(item["id"], title=found_title[:200])
        return self._finish_import(item, original, clip_start, clip_end)

    def import_media_studio(self, path: str, title: str = "", clip_start=0.0, clip_end=None):
        """Importe un fichier de la bibliothèque Media Studio sans le copier."""
        if self.media_studio_root is None:
            raise ValueError("Dossier Media Studio non configuré.")
        relative = path.removeprefix("/data/").lstrip("/")
        source = (self.media_studio_root / relative).resolve()
        if not source.is_relative_to(self.media_studio_root) or not source.is_file():
            raise ValueError("Fichier Media Studio introuvable.")
        item = self.store.create_media(title=title or source.name, source="media_studio",
                                       source_path=path, original_name=source.name,
                                       original_path=str(source), clip_start=clip_start,
                                       clip_end=clip_end)
        self._folder(item["id"])
        return self._finish_import(item, source, clip_start, clip_end)

    def delete(self, media_id: str):
        self.store.delete_media(media_id)
        shutil.rmtree(self.media_dir / media_id, ignore_errors=True)

    # --- traitement -------------------------------------------------------
    def process(self, media_id: str):
        item = self.store.get_media(media_id)
        if not item or not item["audio_path"]:
            return
        try:
            self.store.update_media(media_id, status="transcription", progress=0)
            last = [0.0]

            def progress(value):
                if value - last[0] >= 0.05:
                    last[0] = value
                    self.store.update_media(media_id, progress=round(value * 0.7, 3))

            segments = self.transcriber.transcribe(item["audio_path"], progress)
            self.store.replace_segments(media_id, segments)
            if not segments:
                self.store.update_media(media_id, status="pret", progress=1,
                                        error="Aucune parole reconnue.")
                return
            self.translate(media_id)
        except Exception as exc:
            logger.exception("Transcription échouée")
            self.store.update_media(media_id, status="erreur", error=str(exc)[:300])

    def translate(self, media_id: str):
        """Phonétique + traduction + explication par lots ; une panne n'efface rien."""
        rows = self.store.segments(media_id)
        self.store.update_media(media_id, status="traduction", progress=0.7)
        errors = 0
        batch_size = int(os.getenv("KALAM_BATCH", "12"))
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            try:
                results = self.enricher.enrich_batch(batch)
            except Exception:
                logger.exception("Enrichissement échoué (lot %d)", start)
                errors += 1
                continue
            for seg, res in zip(batch, results):
                self.store.fill_auto(seg["id"], res["phonetic"], res["french"], res["explanation"])
            done = min(start + batch_size, len(rows)) / len(rows)
            self.store.update_media(media_id, progress=round(0.7 + 0.3 * done, 3))
        message = f"{errors} lot(s) sans traduction : relancez « Retraduire »." if errors else ""
        self.store.update_media(media_id, status="pret", progress=1, error=message)
