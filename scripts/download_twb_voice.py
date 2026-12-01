"""Télécharge TWB Voice 1.0 — sous-ensemble Shuwa Arabic (shu).

Lit les fichiers parquet directement via HfFileSystem + pyarrow :
aucune dépendance datasets/torchcodec.

Prérequis :
  1. Créer un compte sur https://huggingface.co
  2. Accepter les termes : https://huggingface.co/datasets/CLEAR-Global/TWB-Voice-dataset-access-terms
  3. Générer un token lecture sur https://huggingface.co/settings/tokens
  4. Définir la variable d'environnement HF_TOKEN  (ou passer --token)

Usage :
  python scripts/download_twb_voice.py
  python scripts/download_twb_voice.py --splits train dev --out data/twb-voice-shu
  python scripts/download_twb_voice.py --no-audio   # texte uniquement (~3 Mo), très rapide

Résultat :
  data/twb-voice-shu/twb_voice_shu.jsonl   ← fusionner dans corpus.jsonl
  data/twb-voice-shu/audio/train/*.wav      ← ~10 h, ~15 Go
  data/twb-voice-shu/audio/dev/*.wav
  data/twb-voice-shu/audio/test/*.wav
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = "datasets/CLEAR-Global/twb-voice-1.0"
LANG = "shu"
ALL_SPLITS = ["train", "dev", "test"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
kalam_base = Path(os.getenv("KALAM_BASE", PROJECT_ROOT))

SPLIT_FILES = {
    "train": [f"train-{i:05d}-of-00009.parquet" for i in range(9)],
    "dev":   ["dev-00000-of-00001.parquet"],
    "test":  ["test-00000-of-00001.parquet"],
}

TEXT_COLS = ["id", "sentence", "duration", "gender", "country_of_origin"]
ALL_COLS  = TEXT_COLS + ["path"]


def ensure_pyarrow():
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        import subprocess
        print("⬇  Installation de pyarrow…")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyarrow"])


def get_token(cli_token):
    token = cli_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("⚠  Aucun token Hugging Face trouvé.")
        print("   → Définis HF_TOKEN dans ton environnement, ou passe --token <ton_token>")
        sys.exit(1)
    return token


def download(splits, out_dir: Path, token: str, no_audio: bool):
    ensure_pyarrow()
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=token)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "twb_voice_shu.jsonl"
    audio_root = out_dir / "audio"

    cols = TEXT_COLS if no_audio else ALL_COLS
    total_rows = 0
    total_seconds = 0.0

    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for split in splits:
            files = SPLIT_FILES.get(split, [])
            print(f"\n⬇  Split '{split}' — {len(files)} fichier(s)…")
            split_dir = audio_root / split
            if not no_audio:
                split_dir.mkdir(parents=True, exist_ok=True)

            for fname in files:
                hf_path = f"{REPO}/{LANG}/{fname}"
                try:
                    with fs.open(hf_path, "rb") as f:
                        tbl = pq.read_table(f, columns=cols)
                except Exception as exc:
                    print(f"   ✗ {fname} : {exc}")
                    continue

                rows = tbl.to_pydict()
                n = len(rows["id"])
                for i in range(n):
                    rec_id = str(rows["id"][i])
                    sentence = str(rows["sentence"][i] or "").strip()
                    duration = float(rows["duration"][i] or 0)
                    gender = str(rows["gender"][i] or "")
                    country = str(rows["country_of_origin"][i] or "")

                    audio_rel = ""
                    if not no_audio:
                        path_cell = rows["path"][i]
                        wav_bytes = path_cell.get("bytes") if isinstance(path_cell, dict) else None
                        if wav_bytes:
                            wav_path = split_dir / f"{rec_id}.wav"
                            if not wav_path.exists():
                                wav_path.write_bytes(wav_bytes)
                            audio_rel = str(wav_path.relative_to(out_dir))

                    entry = {
                        "id": f"twb_shu_{rec_id}",
                        "text": sentence,
                        "source": f"twb_voice_shu/{split}",
                        "language": "shu",
                        "duration": round(duration, 3),
                        "gender": gender,
                        "country": country,
                        "split": split,
                    }
                    if audio_rel:
                        entry["audio"] = audio_rel

                    fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    total_rows += 1
                    total_seconds += duration

                print(f"   ✓ {fname} — {n} enregistrements")

    heures = total_seconds / 3600
    print(f"\n✅  Terminé : {total_rows} enregistrements — {heures:.2f} h de parole")
    print(f"   JSONL → {jsonl_path}")
    if not no_audio:
        print(f"   Audio → {audio_root}/")
    print(f"\n   Pour fusionner dans corpus.jsonl :")
    print(f"   cat {jsonl_path} >> {PROJECT_ROOT / 'corpus.jsonl'}")


def main():
    parser = argparse.ArgumentParser(description="Télécharge TWB Voice 1.0 (shu)")
    parser.add_argument("--splits", nargs="+", default=ALL_SPLITS,
                        choices=ALL_SPLITS, metavar="SPLIT")
    parser.add_argument("--out", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--no-audio", action="store_true",
                        help="Texte uniquement (très rapide, ~3 Mo)")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else kalam_base / "data" / "twb-voice-shu"
    token = get_token(args.token)

    print(f"Dataset : {REPO}/{LANG}")
    print(f"Splits  : {args.splits}")
    print(f"Sortie  : {out_dir}")
    print(f"Mode    : {'texte uniquement' if args.no_audio else 'texte + audio WAV'}")

    download(args.splits, out_dir, token, args.no_audio)


if __name__ == "__main__":
    main()
