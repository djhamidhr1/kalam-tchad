#!/usr/bin/env python3
"""
Fusionne la colonne 'Arabe Tchadien' dans dictionnaire_kalam_tchad.csv
en utilisant les fichiers JSON qui ont déjà l'arabe.

Sources (par ordre de priorité) :
  1. Dictionnaire-complet-arabe-tchadien-avec-fusha.json  (6 936 entrées, SHU + Fusha)
  2. Dictionnaire-arabe-tchadien-francais-anglais.json     (5 146 entrées)

Stratégie de correspondance :
  1. Phonétique SHU exact (insensible à la casse)
  2. Traduction française exacte (si SHU absent)

Sorties :
  - dictionnaire_kalam_tchad_arabe.csv  : CSV complet avec arabe fusionné
  - merge_non_matches.csv               : entrées sans correspondance
"""

import csv, io, json, pathlib

BASE   = pathlib.Path("D:/MesProjets/kalam-tchad-IA/data")
VOCAB  = BASE / "02-vocabulaire"
DICT11 = BASE / "11-dictionnaire"

CSV_IN   = VOCAB / "dictionnaire_kalam_tchad.csv"
CSV_OUT  = VOCAB / "dictionnaire_kalam_tchad_arabe.csv"
CSV_MISS = VOCAB / "merge_non_matches.csv"


def load_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(io.StringIO(f.read()), delimiter=";"))


def load_json_entries(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return raw.get("entrees", raw) if isinstance(raw, dict) else raw


def arabic_str(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return value.get("texte", "").strip()
    return ""


def build_lookups(*json_paths):
    by_shu = {}
    by_fr  = {}
    for path in json_paths:
        for entry in load_json_entries(path):
            shu = entry.get("Phonétique SHU", entry.get("Phonétique", "")).strip().lower()
            fr  = entry.get("Français", "").strip().lower()
            ar  = arabic_str(entry.get("Arabe Tchadien", ""))
            if not ar:
                continue
            if shu and shu not in by_shu:
                by_shu[shu] = ar
            if fr and fr not in by_fr:
                by_fr[fr] = ar
    return by_shu, by_fr


def main():
    print("Chargement des sources JSON…")
    by_shu, by_fr = build_lookups(
        DICT11 / "Dictionnaire-complet-arabe-tchadien-avec-fusha.json",
        DICT11 / "Dictionnaire-arabe-tchadien-francais-anglais.json",
    )
    print(f"  {len(by_shu)} entrées indexées par SHU")
    print(f"  {len(by_fr)} entrées indexées par Français")

    rows = load_csv(CSV_IN)
    print(f"\nCSV source : {len(rows)} lignes")

    filled_shu = filled_fr = 0
    unmatched = []

    for row in rows:
        shu = row.get("Phonétique SHU", "").strip().lower()
        fr  = row.get("Français", "").strip().lower()

        if shu in by_shu:
            row["Arabe Tchadien"] = by_shu[shu]
            filled_shu += 1
        elif fr in by_fr:
            row["Arabe Tchadien"] = by_fr[fr]
            filled_fr += 1
        else:
            unmatched.append(row)

    total   = len(rows)
    matched = filled_shu + filled_fr
    print(f"\nRésultats :")
    print(f"  Match par SHU      : {filled_shu:4d} ({filled_shu/total*100:.1f}%)")
    print(f"  Match par Français : {filled_fr:4d} ({filled_fr/total*100:.1f}%)")
    print(f"  Total fusionné     : {matched:4d} ({matched/total*100:.1f}%)")
    print(f"  Non matchés        : {len(unmatched):4d} ({len(unmatched)/total*100:.1f}%)")

    fieldnames = ["Phonétique SHU", "Arabe Tchadien", "Français", "Anglais", "Grammaire"]

    with open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"\nFichier fusionné → {CSV_OUT}")

    with open(CSV_MISS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        w.writeheader()
        w.writerows(unmatched)
    print(f"Non matchés       → {CSV_MISS}")

    if unmatched:
        print(f"\n=== Exemples non matchés ===")
        for r in unmatched[:8]:
            print(f"  {r['Phonétique SHU']:25s} | {r['Français']}")


if __name__ == "__main__":
    main()
