#!/usr/bin/env python3
"""
Prépare le jeu de données ASR pour le fine-tuning de Whisper sur l'arabe tchadien (shu).

Entrées :
  $KALAM_BASE/data/03-bible/audio_urls.json          — 1 051 chapitres avec URL MP3
  $KALAM_BASE/data/03-bible/bible_corpus_final.jsonl — 31 022 versets (text_arab + text_latin)

Sortie (dans $KALAM_BASE/data/asr-dataset/) :
  metadata.jsonl — { "audio_path": "...", "text": "...", "language": "shu", "ref": "..." }
  *.mp3          — fichiers audio téléchargés (si --download)

Utilisation :
  python scripts/prepare_asr_dataset.py --preview       # résumé sans téléchargement
  python scripts/prepare_asr_dataset.py --download      # télécharge les MP3

Format de sortie compatible HuggingFace datasets :
  datasets.load_dataset("audiofolder", data_dir="data/asr-dataset")

Fine-tuning recommandé :
  Modèle de base : openai/whisper-small  (244 M paramètres, multilingue)
  Notebook Colab : notebooks/finetune_whisper_shu.ipynb
  WER de référence (Whisper large-v3 sans fine-tune) : ~37 % sur dialectes
  WER cible après fine-tune sur 20 h Bible SHU : ~15-20 %
"""

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request

KALAM_BASE = pathlib.Path(os.environ.get("KALAM_BASE", "."))
DATA       = KALAM_BASE / "data"
OUT_DIR    = DATA / "asr-dataset"

AUDIO_URLS_PATH = DATA / "03-bible" / "audio_urls.json"
CORPUS_PATH     = DATA / "03-bible" / "bible_corpus_final.jsonl"


def load_audio_urls():
    with open(AUDIO_URLS_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_corpus():
    verses = {}
    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            v = json.loads(line)
            key = f"{v['book']}_{v['chapter']}"
            verses.setdefault(key, []).append(v)
    return verses


def chapter_text(verses_list):
    return " ".join(v["text_arab"] for v in verses_list if v.get("text_arab", "").strip())


def chapter_text_latin(verses_list):
    return " ".join(v["text_latin"] for v in verses_list if v.get("text_latin", "").strip())


def build_metadata(audio_urls, verses_by_chapter):
    records = []
    missing_text = 0
    for ref, info in audio_urls.items():
        key = f"{info['book']}_{info['chapter']}"
        verse_list = verses_by_chapter.get(key, [])
        text_arab  = chapter_text(verse_list)
        if not text_arab:
            missing_text += 1
            continue
        records.append({
            "ref":        ref,
            "audio_path": f"{ref}.mp3",
            "url":        info["mp3"],
            "text":       text_arab,
            "text_latin": chapter_text_latin(verse_list),
            "language":   "shu",
            "book":       info["book"],
            "chapter":    info["chapter"],
            "n_verses":   len(verse_list),
        })
    return records, missing_text


def download_mp3(url, dest_path, retries=2):
    for attempt in range(retries + 1):
        try:
            urllib.request.urlretrieve(url, dest_path)
            return True
        except Exception as e:
            if attempt < retries:
                time.sleep(2)
            else:
                print(f"  ERREUR {dest_path.name}: {e}", file=sys.stderr)
                return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview",  action="store_true", help="Résumé sans téléchargement")
    parser.add_argument("--download", action="store_true", help="Télécharge les MP3")
    parser.add_argument("--limit",    type=int, default=0,  help="Limite N fichiers (test)")
    args = parser.parse_args()

    print("Chargement des données…")
    audio_urls        = load_audio_urls()
    verses_by_chapter = load_corpus()

    records, missing = build_metadata(audio_urls, verses_by_chapter)
    total_verses = sum(r["n_verses"] for r in records)

    print(f"\n=== Résumé du jeu de données ASR SHU ===")
    print(f"  Chapitres avec audio + texte : {len(records):5d}")
    print(f"  Chapitres sans texte arabe   : {missing:5d}")
    print(f"  Versets couverts             : {total_verses:5d}")
    print(f"  Durée estimée (~1 min/chap.) : ~{len(records)} min  (~{len(records)//60} h)")
    print(f"  Langue                       : arabe tchadien (shu)")
    print(f"  Modèle recommandé            : openai/whisper-small")

    if args.preview:
        print(f"\n=== 3 exemples ===")
        for r in records[:3]:
            print(f"  {r['ref']:12s}  {r['n_verses']} versets  {r['text'][:60]}…")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "metadata.jsonl"
    sample = records[:args.limit] if args.limit else records

    with open(meta_path, "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps({k: v for k, v in r.items() if k != "url"}, ensure_ascii=False) + "\n")
    print(f"\nMétadonnées → {meta_path}  ({len(sample)} entrées)")

    if args.download:
        print(f"\nTéléchargement de {len(sample)} MP3…")
        ok = fail = 0
        for i, r in enumerate(sample, 1):
            dest = OUT_DIR / r["audio_path"]
            if dest.exists():
                ok += 1
                continue
            success = download_mp3(r["url"], dest)
            if success:
                ok += 1
                if i % 50 == 0:
                    print(f"  {i}/{len(sample)}…")
            else:
                fail += 1
        print(f"  Téléchargés : {ok} | Erreurs : {fail}")
    else:
        print("\nAjouter --download pour télécharger les MP3.")
