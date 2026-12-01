#!/usr/bin/env python3
"""
Sépare la voix de la musique dans les chapitres audio de la Bible arabe tchadienne.

Utilise Demucs 4.x (--two-stems=vocals) pour isoler la piste vocale.
Le venv Demucs doit être activé, ou le chemin DEMUCS_EXE configuré.

Flux de travail :
  1. Télécharger les chapitres :
       python scripts/prepare_asr_dataset.py --download

  2. Séparer les voix (ce script) :
       python scripts/separate_bible_vocals.py --input data/asr-dataset --output data/asr-vocals
       python scripts/separate_bible_vocals.py --input data/asr-dataset --output data/asr-vocals --limit 10

  3. Mettre à jour le dataset ASR :
       python scripts/separate_bible_vocals.py --update-meta

Résultat : data/asr-vocals/<REF>.mp3  (voix seule, musique retirée)
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

KALAM_BASE = pathlib.Path(os.environ.get("KALAM_BASE", "."))

DEMUCS_EXE = os.environ.get(
    "DEMUCS_EXE",
    r"D:\vedio\voice-cloning\venv\Scripts\demucs.exe",
)

# Modèle Demucs : htdemucs est le meilleur rapport qualité/vitesse
DEMUCS_MODEL = "htdemucs"


def find_vocals_file(demucs_out_dir: pathlib.Path, stem_name: str = "vocals") -> pathlib.Path | None:
    for p in demucs_out_dir.rglob("*.mp3"):
        if p.stem == stem_name:
            return p
    for p in demucs_out_dir.rglob("*.wav"):
        if p.stem == stem_name:
            return p
    return None


def separate_one(mp3_path: pathlib.Path, out_dir: pathlib.Path, tmpdir: pathlib.Path) -> bool:
    dest = out_dir / mp3_path.name
    if dest.exists():
        return True

    result = subprocess.run(
        [
            DEMUCS_EXE,
            "--two-stems=vocals",
            "--model", DEMUCS_MODEL,
            "--mp3",
            "--mp3-bitrate", "128",
            "-o", str(tmpdir),
            str(mp3_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"  ERREUR {mp3_path.name}: {result.stderr[-300:]}", file=sys.stderr)
        return False

    vocals = find_vocals_file(tmpdir)
    if not vocals:
        print(f"  ERREUR {mp3_path.name}: fichier vocals introuvable dans {tmpdir}", file=sys.stderr)
        return False

    shutil.move(str(vocals), str(dest))
    shutil.rmtree(tmpdir, ignore_errors=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default=str(KALAM_BASE / "data" / "asr-dataset"),
                        help="Dossier contenant les MP3 téléchargés")
    parser.add_argument("--output", default=str(KALAM_BASE / "data" / "asr-vocals"),
                        help="Dossier de sortie pour les pistes vocales")
    parser.add_argument("--limit",  type=int, default=0,
                        help="Traiter N fichiers seulement (test)")
    parser.add_argument("--update-meta", action="store_true",
                        help="Réécrire metadata.jsonl pour pointer vers asr-vocals/")
    args = parser.parse_args()

    if not pathlib.Path(DEMUCS_EXE).exists():
        sys.exit(f"Demucs introuvable : {DEMUCS_EXE}\n"
                 "Définir DEMUCS_EXE ou activer le venv voice-cloning.")

    in_dir  = pathlib.Path(args.input)
    out_dir = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    mp3_files = sorted(in_dir.glob("*.mp3"))
    if args.limit:
        mp3_files = mp3_files[:args.limit]

    if not mp3_files:
        sys.exit(f"Aucun MP3 dans {in_dir}.\n"
                 "Lancer d'abord : python scripts/prepare_asr_dataset.py --download")

    print(f"Séparation voix/musique : {len(mp3_files)} fichiers")
    print(f"  Entrée  : {in_dir}")
    print(f"  Sortie  : {out_dir}")
    print(f"  Modèle  : {DEMUCS_MODEL}")
    print()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ok = fail = skip = 0

        for i, mp3 in enumerate(mp3_files, 1):
            if (out_dir / mp3.name).exists():
                skip += 1
                continue

            success = separate_one(mp3, out_dir, tmp)
            if success:
                ok += 1
            else:
                fail += 1

            if i % 10 == 0 or i == len(mp3_files):
                print(f"  [{i}/{len(mp3_files)}] ok={ok} fail={fail} skip={skip}")

    print(f"\nTerminé : {ok} voix extraites | {fail} erreurs | {skip} déjà traités")

    if args.update_meta:
        meta_in  = in_dir / "metadata.jsonl"
        meta_out = out_dir / "metadata.jsonl"
        if not meta_in.exists():
            print(f"metadata.jsonl introuvable dans {in_dir}, skip --update-meta")
            return
        updated = []
        with open(meta_in, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                vocal_file = out_dir / r["audio_path"]
                if vocal_file.exists():
                    updated.append(r)
        with open(meta_out, "w", encoding="utf-8") as f:
            for r in updated:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"metadata.jsonl vocal → {meta_out} ({len(updated)} entrées)")


if __name__ == "__main__":
    main()
