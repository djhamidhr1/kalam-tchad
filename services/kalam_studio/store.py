"""Stockage SQLite des médias et des segments révisés.

Les valeurs automatiques (auto_*) ne sont jamais écrasées par une correction :
on garde ainsi la proposition d'origine à côté de la version relue.
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

STATUSES = ("a_relire", "valide")
EDITABLE = ("phonetic", "french", "explanation", "status")
SORTS = {
    "chrono": "m.created DESC, s.start ASC",
    "recent": "s.updated DESC",
    "phonetic": "lower(s.phonetic) ASC, s.start ASC",
    "duration": "(s.end - s.start) DESC",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL,
  source_url TEXT NOT NULL DEFAULT '', source_path TEXT NOT NULL DEFAULT '',
  original_name TEXT NOT NULL DEFAULT '', original_path TEXT NOT NULL,
  audio_path TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT 'audio',
  clip_start REAL NOT NULL DEFAULT 0, clip_end REAL,
  duration REAL NOT NULL DEFAULT 0, status TEXT NOT NULL,
  progress REAL NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '',
  created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS segments (
  id TEXT PRIMARY KEY, media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
  arabic TEXT NOT NULL DEFAULT '', phonetic TEXT NOT NULL DEFAULT '',
  french TEXT NOT NULL DEFAULT '', explanation TEXT NOT NULL DEFAULT '',
  auto_phonetic TEXT NOT NULL DEFAULT '', auto_french TEXT NOT NULL DEFAULT '',
  auto_explanation TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'a_relire',
  created TEXT NOT NULL, updated TEXT NOT NULL, UNIQUE(media_id, idx));
CREATE INDEX IF NOT EXISTS segments_media ON segments(media_id, start);
CREATE INDEX IF NOT EXISTS segments_status ON segments(status, updated);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class KalamStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # --- médias -----------------------------------------------------------
    def create_media(self, **fields):
        media_id = uuid4().hex[:16]
        stamp = now()
        row = {"id": media_id, "status": "importe", "created": stamp, "updated": stamp, **fields}
        columns = ", ".join(row)
        with self.connect() as db:
            db.execute(f"INSERT INTO media ({columns}) VALUES ({', '.join('?' * len(row))})",
                       tuple(row.values()))
        return self.get_media(media_id)

    def update_media(self, media_id, **fields):
        if not fields:
            return
        assignments = ", ".join(f"{name}=?" for name in fields)
        with self.connect() as db:
            db.execute(f"UPDATE media SET {assignments}, updated=? WHERE id=?",
                       (*fields.values(), now(), media_id))

    def get_media(self, media_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT m.*, (SELECT count(*) FROM segments WHERE media_id=m.id) AS segment_count,"
                " (SELECT count(*) FROM segments WHERE media_id=m.id AND status='valide') AS validated_count"
                " FROM media m WHERE m.id=?", (media_id,)).fetchone()
        return dict(row) if row else None

    def list_media(self, limit=200):
        with self.connect() as db:
            rows = db.execute(
                "SELECT m.*, (SELECT count(*) FROM segments WHERE media_id=m.id) AS segment_count,"
                " (SELECT count(*) FROM segments WHERE media_id=m.id AND status='valide') AS validated_count"
                " FROM media m ORDER BY m.created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def media_by_status(self, *statuses):
        marks = ", ".join("?" * len(statuses))
        with self.connect() as db:
            rows = db.execute(f"SELECT id FROM media WHERE status IN ({marks}) ORDER BY created",
                              statuses).fetchall()
        return [row["id"] for row in rows]

    def delete_media(self, media_id):
        with self.connect() as db:
            db.execute("DELETE FROM media WHERE id=?", (media_id,))

    # --- segments ---------------------------------------------------------
    def replace_segments(self, media_id, segments):
        """Remplace les segments automatiques d'un média (nouvelle transcription)."""
        stamp = now()
        with self.connect() as db:
            db.execute("DELETE FROM segments WHERE media_id=?", (media_id,))
            db.executemany(
                "INSERT INTO segments (id, media_id, idx, start, end, arabic, phonetic, french,"
                " explanation, auto_phonetic, auto_french, auto_explanation, status, created, updated)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'a_relire',?,?)",
                [(uuid4().hex[:16], media_id, i, seg["start"], seg["end"], seg.get("arabic", ""),
                  seg.get("phonetic", ""), seg.get("french", ""), seg.get("explanation", ""),
                  seg.get("phonetic", ""), seg.get("french", ""), seg.get("explanation", ""),
                  stamp, stamp) for i, seg in enumerate(segments)])

    def fill_auto(self, segment_id, phonetic, french, explanation):
        """Écrit une proposition automatique sans toucher aux segments déjà relus."""
        with self.connect() as db:
            db.execute(
                "UPDATE segments SET auto_phonetic=?, auto_french=?, auto_explanation=?,"
                " phonetic=CASE WHEN status='valide' THEN phonetic ELSE ? END,"
                " french=CASE WHEN status='valide' THEN french ELSE ? END,"
                " explanation=CASE WHEN status='valide' THEN explanation ELSE ? END, updated=?"
                " WHERE id=?",
                (phonetic, french, explanation, phonetic, french, explanation, now(), segment_id))

    def segments(self, media_id):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM segments WHERE media_id=? ORDER BY start, idx",
                              (media_id,)).fetchall()
        return [dict(row) for row in rows]

    def get_segment(self, segment_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM segments WHERE id=?", (segment_id,)).fetchone()
        return dict(row) if row else None

    def update_segment(self, segment_id, changes):
        fields = {k: v for k, v in changes.items() if k in EDITABLE and v is not None}
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError("Statut inconnu")
        if fields:
            assignments = ", ".join(f"{name}=?" for name in fields)
            with self.connect() as db:
                db.execute(f"UPDATE segments SET {assignments}, updated=? WHERE id=?",
                           (*fields.values(), now(), segment_id))
        return self.get_segment(segment_id)

    def search(self, query="", status="", media_id="", sort="chrono", limit=100, offset=0):
        clauses, params = [], []
        if query:
            like = f"%{query.lower()}%"
            clauses.append("(lower(s.phonetic) LIKE ? OR lower(s.french) LIKE ?"
                           " OR lower(s.explanation) LIKE ? OR s.arabic LIKE ? OR lower(m.title) LIKE ?)")
            params += [like, like, like, f"%{query}%", like]
        if status:
            clauses.append("s.status=?")
            params.append(status)
        if media_id:
            clauses.append("s.media_id=?")
            params.append(media_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        order = SORTS.get(sort, SORTS["chrono"])
        with self.connect() as db:
            total = db.execute(f"SELECT count(*) FROM segments s JOIN media m ON m.id=s.media_id {where}",
                               params).fetchone()[0]
            rows = db.execute(
                f"SELECT s.*, m.title AS media_title FROM segments s JOIN media m ON m.id=s.media_id"
                f" {where} ORDER BY {order} LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
        return total, [dict(row) for row in rows]

    def all_segments(self, status=""):
        _, rows = self.search(status=status, limit=1_000_000)
        return rows
