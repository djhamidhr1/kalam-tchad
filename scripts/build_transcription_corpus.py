"""
build_transcription_corpus.py
Construit les segments RAG depuis les 9 174 fichiers de transcription JSON/JSONL.

Sources :
  1. Bible MP3 (1 051 chapitres Groq) — arabe tchadien écrit
  2. WAV individuels (8 118 fichiers) — phonétique latin
  3. Parquet JSONL (14 fichiers, 8 245 entrées) — phonétique latin + lot + durée
  4. Film JESUS (3 fichiers JSON horodatés)

Sortie : data/transcription_segments.jsonl
"""

import json, glob, hashlib, re, os, sys
from pathlib import Path

BASE = Path(__file__).parent
DONNEES = BASE / "DONNEES" / "AUDIO"
OUT = BASE / "data" / "transcription_segments.jsonl"
MAX_CHARS = 400   # taille max d'un segment

# ──────────────────────────────────────────────
def make_id(text: str, source: str) -> str:
    h = hashlib.md5((text + "|" + source).encode()).hexdigest()
    return h[:24]

def split_text(text: str, source: str) -> list:
    """Découpe un texte long en segments de MAX_CHARS."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= MAX_CHARS:
        return [{"id": make_id(text, source), "text": text, "source": source}]
    segs = []
    current = ""
    for sentence in re.split(r'(?<=[.!؟\n])\s+', text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= MAX_CHARS:
            current = (current + " " + sentence).strip()
        else:
            if current:
                segs.append({"id": make_id(current, source), "text": current, "source": source})
            if len(sentence) > MAX_CHARS:
                words = sentence.split()
                chunk = ""
                for w in words:
                    if len(chunk) + len(w) + 1 <= MAX_CHARS:
                        chunk = (chunk + " " + w).strip()
                    else:
                        if chunk:
                            segs.append({"id": make_id(chunk, source), "text": chunk, "source": source})
                        chunk = w
                current = chunk
            else:
                current = sentence
    if current:
        segs.append({"id": make_id(current, source), "text": current, "source": source})
    return segs

# ──────────────────────────────────────────────
def source_1_bible_mp3() -> list:
    """1 051 chapitres bibliques — transcription Groq arabe tchadien."""
    print("Source 1 — Bible MP3 Groq...")
    files = glob.glob(str(DONNEES / "bible-arabe-tchadien" / "audio_mp3" / "*.transcription.json"))
    segs = []
    for fp in sorted(files):
        try:
            with open(fp, encoding="utf-8") as f:
                d = json.load(f)
            livre = d.get("livre", "")
            chapitre = d.get("chapitre", "")
            for t in d.get("transcriptions", []):
                texte = t.get("texte", "").strip()
                if not texte:
                    continue
                src = f"bible_mp3_transcription/{livre}_{chapitre:03d}" if isinstance(chapitre, int) else f"bible_mp3_transcription/{livre}_{chapitre}"
                segs.extend(split_text(texte, src))
        except Exception as e:
            print(f"  ERREUR {fp}: {e}")
    print(f"  -> {len(segs)} segments depuis {len(files)} chapitres")
    return segs

def source_2_parquet_jsonl() -> list:
    """Parquet JSONL (14 fichiers, ~8 245 entrees) — phonetique latin."""
    print("Source 2 — Parquet JSONL...")
    files = glob.glob(str(DONNEES / "audio" / "parquet" / "shu" / "*.transcriptions.jsonl"))
    segs = []
    seen_ids = set()
    for fp in sorted(files):
        lot = Path(fp).name.split("-")[0]
        if lot == "rejected":
            continue
        try:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    texte = d.get("texte", "").strip()
                    entry_id = d.get("id", "")
                    if not texte or entry_id in seen_ids:
                        continue
                    seen_ids.add(entry_id)
                    source = f"parquet_transcription/{lot}"
                    segs.append({"id": make_id(texte, source), "text": texte, "source": source})
        except Exception as e:
            print(f"  ERREUR {fp}: {e}")
    print(f"  -> {len(segs)} segments depuis {len(files)} fichiers Parquet")
    return segs

def source_3_wav_json() -> list:
    """8 118 WAV JSON — prend ceux absents des Parquet."""
    print("Source 3 — WAV JSON individuels (complementaires)...")
    parquet_texts = set()
    for fp in glob.glob(str(DONNEES / "audio" / "parquet" / "shu" / "*.transcriptions.jsonl")):
        lot = Path(fp).name.split("-")[0]
        if lot == "rejected":
            continue
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    t = json.loads(line).get("texte", "").strip()
                    if t:
                        parquet_texts.add(t)

    files = glob.glob(str(DONNEES / "audio" / "wav" / "*.transcription.json"))
    segs = []
    skip = 0
    for fp in sorted(files):
        try:
            with open(fp, encoding="utf-8") as f:
                d = json.load(f)
            texte = d.get("texte", "").strip()
            if not texte:
                continue
            if texte in parquet_texts:
                skip += 1
                continue
            lot = d.get("lot", "wav")
            source = f"wav_transcription/{lot}"
            segs.append({"id": make_id(texte, source), "text": texte, "source": source})
        except Exception as e:
            print(f"  ERREUR {fp}: {e}")
    print(f"  -> {len(segs)} segments ajoutés, {skip} dédupliqués vs Parquet")
    return segs

def source_4_jesus() -> list:
    """Film JESUS — 3 fichiers JSON horodates."""
    print("Source 4 — Film JESUS...")
    segs = []
    files = glob.glob(str(DONNEES / "bible-arabe-tchadien" / "*.transcription.json"))
    for fp in sorted(files):
        fname = Path(fp).stem.replace(".mp3", "").replace(".mp4", "")
        langue = "shu" if "arabe" in fname else "fr"
        try:
            with open(fp, encoding="utf-8") as f:
                d = json.load(f)
            for t in d.get("transcriptions", []):
                donnees = t.get("donnees", {})
                segments = donnees.get("segments", [])
                buf = ""
                for seg in segments:
                    txt = seg.get("text", "").strip()
                    if not txt:
                        continue
                    if len(buf) + len(txt) + 1 <= MAX_CHARS:
                        buf = (buf + " " + txt).strip()
                    else:
                        if buf:
                            source = f"jesus_transcription/{fname}/{langue}"
                            segs.append({"id": make_id(buf, source), "text": buf, "source": source})
                        buf = txt
                if buf:
                    source = f"jesus_transcription/{fname}/{langue}"
                    segs.append({"id": make_id(buf, source), "text": buf, "source": source})
        except Exception as e:
            print(f"  ERREUR {fp}: {e}")
    print(f"  -> {len(segs)} segments depuis film JESUS")
    return segs

# ──────────────────────────────────────────────
def main():
    all_segs = []
    all_segs.extend(source_1_bible_mp3())
    all_segs.extend(source_2_parquet_jsonl())
    all_segs.extend(source_3_wav_json())
    all_segs.extend(source_4_jesus())

    # Deduplication par ID
    seen = set()
    deduped = []
    for s in all_segs:
        if s["id"] not in seen:
            seen.add(s["id"])
            deduped.append(s)

    print(f"\nTotal brut : {len(all_segs)}, après déduplication : {len(deduped)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for s in deduped:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    size_mb = OUT.stat().st_size / 1024 / 1024
    print(f"Ecrit -> {OUT}  ({len(deduped)} segments, {size_mb:.1f} Mo)")

if __name__ == "__main__":
    main()
