"""OCR complet colonne Arabe — Lexiques SIL EN + FR."""
import os
import fitz, easyocr, json, csv, io, re
import numpy as np
from pathlib import Path
from PIL import Image

BASE  = Path(os.environ.get("KALAM_BASE", ".")) / "data"
PDFS  = BASE / "00-livres-originaux/SIL-livres"
OUT   = BASE / "02-vocabulaire"
PDF_EN = PDFS / "SHU_Lexique_arabe_anglais_2016.pdf"
PDF_FR = PDFS / "SHU_Lexique_arabe_francais_11e_2021.pdf"
DICT_CSV = OUT / "dictionnaire_kalam_tchad.csv"
OCR_JSON = OUT / "ocr_arabe_resultats.json"

print("Chargement EasyOCR (ar+en)...", flush=True)
reader = easyocr.Reader(['ar','en'], gpu=False, verbose=False)

def is_arabic(text):
    return bool(re.search(r'[\u0600-\u06FF]', text))

def ocr_page(doc, pnum):
    page = doc[pnum]
    pix  = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img  = np.array(Image.open(io.BytesIO(pix.tobytes('png'))))
    results = reader.readtext(img, detail=1)
    by_y = {}
    for bbox, text, conf in results:
        if conf < 0.3: continue
        mid_y = int((bbox[0][1] + bbox[2][1]) / 2)
        y_key = int(mid_y / 25) * 25
        mid_x = (bbox[0][0] + bbox[2][0]) / 2
        if y_key not in by_y:
            by_y[y_key] = {'phonetic': '', 'arabic': '', 'rest': ''}
        if mid_x < 160:
            by_y[y_key]['phonetic'] += text + ' '
        elif is_arabic(text):
            by_y[y_key]['arabic'] += text + ' '
        else:
            by_y[y_key]['rest'] += text + ' '
    vocab = {}
    for y_key, row in by_y.items():
        ph = row['phonetic'].strip()
        ar = row['arabic'].strip()
        if ph and ar and len(ph) > 1:
            vocab[ph.lower()] = ar
    return vocab

# --- OCR Lexique EN ---
print(f"\nOCR Lexique EN : {PDF_EN.name}", flush=True)
vocab_en = {}
doc_en = fitz.open(str(PDF_EN))
for pnum in range(5, len(doc_en)):
    result = ocr_page(doc_en, pnum)
    vocab_en.update(result)
    if pnum % 20 == 0:
        print(f"  Page {pnum}/{len(doc_en)} — {len(vocab_en)} entrées", flush=True)
doc_en.close()
print(f"  Total EN : {len(vocab_en)} entrées avec arabe", flush=True)

# --- OCR Lexique FR ---
print(f"\nOCR Lexique FR : {PDF_FR.name}", flush=True)
vocab_fr = {}
doc_fr = fitz.open(str(PDF_FR))
for pnum in range(5, len(doc_fr)):
    result = ocr_page(doc_fr, pnum)
    vocab_fr.update(result)
    if pnum % 20 == 0:
        print(f"  Page {pnum}/{len(doc_fr)} — {len(vocab_fr)} entrées", flush=True)
doc_fr.close()
print(f"  Total FR : {len(vocab_fr)} entrées avec arabe", flush=True)

# --- Fusion ---
vocab_all = {}
vocab_all.update(vocab_en)
vocab_all.update(vocab_fr)
print(f"\nTotal fusionné : {len(vocab_all)} entrées uniques avec arabe", flush=True)

# --- Sauvegarder JSON ---
with open(OCR_JSON, 'w', encoding='utf-8') as f:
    json.dump(vocab_all, f, ensure_ascii=False, indent=2)
print(f"Sauvegardé : {OCR_JSON}", flush=True)

# --- Mettre à jour dictionnaire CSV ---
rows_updated = 0
rows_total = 0
updated_rows = []
with open(DICT_CSV, encoding='utf-8') as f:
    reader_csv = csv.DictReader(f)
    fieldnames = reader_csv.fieldnames
    for row in reader_csv:
        rows_total += 1
        ph = row.get('Phonétique SHU', '').strip().lower()
        if not row.get('Arabe Tchadien', '').strip():
            if ph in vocab_all:
                row['Arabe Tchadien'] = vocab_all[ph]
                rows_updated += 1
            else:
                # Essai variantes
                for key in vocab_all:
                    if ph == key.replace('-','').replace(' ','') or key == ph.replace('-','').replace(' ',''):
                        row['Arabe Tchadien'] = vocab_all[key]
                        rows_updated += 1
                        break
        updated_rows.append(row)

# Sauvegarder CSV mis à jour
csv_updated = OUT / "dictionnaire_kalam_tchad_avec_arabe.csv"
with open(csv_updated, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(updated_rows)

print(f"\nDictionnaire mis à jour :")
print(f"  Total lignes : {rows_total}")
print(f"  Lignes avec arabe ajouté : {rows_updated} ({rows_updated/rows_total*100:.1f}%)")
print(f"  Fichier : {csv_updated}")
