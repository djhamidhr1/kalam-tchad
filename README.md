# Kalam Tchad

Outils libres pour l'**arabe tchadien** (code ISO 639-3 `shu`), une langue parlée par plusieurs millions de personnes au Tchad, au Cameroun, au Nigeria et au Soudan, qui manque presque totalement d'outils numériques.

*Open-source tooling for Chadian Arabic (`shu`), a widely spoken but low-resource language.*

---

## Fiche langue

| Champ | Valeur |
|---|---|
| Nom | Arabe tchadien |
| Code ISO 639-3 | `shu` |
| Famille | Sémitique → Arabe → Dialecte Maghrebi-Est |
| Locuteurs | ~2–5 millions (Tchad, Cameroun, Nigeria, Soudan) |
| Statut numérique | Sous-doté (*low-resource*) |
| Systèmes d'écriture | Arabe (script shu) + Latin (translittération SHU) |

---

## Corpus et ressources

| Ressource | Volume | Source |
|---|---|---|
| Corpus RAG | 197 722 segments JSONL | Lexiques SIL + Bible + phonétique |
| Dictionnaire | 3 787 mots (Phonétique SHU ↔ Arabe ↔ FR ↔ EN) | SIL Tchad |
| Bible arabe tchadien | 31 022 versets | SIL / Faith Comes By Hearing |
| Audio Bible | 1 051 chapitres MP3 (~17 h) | Faith Comes By Hearing |
| Index FAISS | 100 070 vecteurs (partiel) | sentence-transformers |

> **Le dépôt ne contient aucune donnée.** Voir [DATA.md](DATA.md) pour reconstruire le corpus.

---

## Structure du dépôt

| Dossier / Fichier | Rôle |
|---|---|
| `services/kalam_studio/` | **Kalam Studio** : import médias (yt-dlp, FFmpeg), transcription Whisper, révision humaine, lexique arabe ↔ latin, export SRT |
| `services/kalam_dev.py` | API FastAPI de développement (port 5080), protégée par jeton |
| `services/static/kalam.html` | Interface web de révision |
| `scripts/merge_arabic_column.py` | Fusionne la colonne Arabe du dictionnaire (JSON → CSV) |
| `scripts/prepare_asr_dataset.py` | Prépare le dataset audio pour fine-tuner Whisper |
| `scripts/rebuild_index_fast.py` | Reconstruit l'index FAISS (CPU ou GPU Colab) |
| `scripts/build_vocabulaire.py` | Parse les lexiques SIL en segments RAG |
| `notebooks/finetune_whisper_shu.ipynb` | Notebook Colab : fine-tune Whisper small sur SHU |
| `tests/` | Tests pytest |

---

## Démarrer

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env             # adapter KALAM_BASE et KALAM_TOKEN
uvicorn services.kalam_dev:app --host 127.0.0.1 --port 5080
```

FFmpeg doit être installé et accessible dans le PATH pour l'import de médias.

```bash
pytest -q
```

Certains tests sont ignorés sous Windows (verrou `fcntl`) ou sans FFmpeg.

---

## Pipeline ASR (reconnaissance vocale)

Le modèle de base recommandé est **`openai/whisper-small`** (244 M paramètres, multilingue).

```
1. Préparer le dataset audio
   python scripts/prepare_asr_dataset.py --preview       # résumé
   python scripts/prepare_asr_dataset.py --download      # télécharge ~17 h de MP3

2. Fine-tuner dans Colab (GPU T4 ou A100)
   → notebooks/finetune_whisper_shu.ipynb

3. Évaluer le WER
   WER de référence (Whisper large-v3 sans fine-tune) : ~37 %
   WER cible après fine-tune sur 17 h SHU            : ~15–20 %
```

**Ressources de référence :** [Arabic Speech Handbook](https://github.com/h9-tec/Arabic-Speech-Handbook) — guide complet ASR/TTS arabe avec 30+ dialectes, datasets, modèles et benchmarks.

---

## Pipeline RAG (recherche sémantique)

```
1. Reconstruire l'index FAISS
   python scripts/rebuild_index_fast.py          # CPU (lent)
   → ou colab_rebuild_faiss.ipynb                # GPU T4 Colab (recommandé)

2. Interroger l'API
   curl -H "x-kalam-token: $KALAM_TOKEN" \
        "http://127.0.0.1:5080/search?q=salam"
```

---

## Évaluation

| Tâche | Métrique | Outil |
|---|---|---|
| ASR | WER (Word Error Rate) | `evaluate` + `jiwer` |
| RAG | Précision@k | `rag_search.py --eval` |
| Dictionnaire | Couverture arabe | `merge_arabic_column.py` |

Normalisation arabe recommandée avant calcul WER :

```python
import re

def normalize_arabic(text: str) -> str:
    text = re.sub(r'[ً-ٟ]', '', text)  # diacritiques
    text = re.sub(r'[أإآ]', 'ا', text)           # hamza unifiée
    text = text.replace('ة', 'ه')               # ta marbuta
    return text.strip()
```

---

## Contribuer

Les contributions sont bienvenues, en particulier de la part de **locuteurs de l'arabe tchadien** :

- Relecture et correction de transcriptions
- Ajout de mots manquants dans le lexique (256 mots sans arabe)
- Enregistrements audio pour enrichir le dataset
- Traductions FR ↔ SHU ↔ EN

Ouvrez une *issue* ou une *pull request*.

---

## Données

**Le dépôt ne contient aucune donnée.** Les sources utilisées (lexiques, textes, enregistrements) appartiennent à leurs ayants droit. Voir [DATA.md](DATA.md).

Les scripts lisent les données dans le dossier indiqué par la variable `KALAM_BASE`.

---

## Licence

Code sous licence [MIT](LICENSE). Les données appartiennent à leurs ayants droit respectifs — voir [DATA.md](DATA.md).
