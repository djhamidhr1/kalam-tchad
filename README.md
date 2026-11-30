# Kalam Tchad

Outils libres pour l'**arabe tchadien** (code ISO 639-3 `shu`), une langue parlée par plusieurs millions de personnes au Tchad, au Cameroun, au Nigeria et au Soudan, qui manque presque totalement d'outils numériques.

*Open-source tooling for Chadian Arabic (`shu`), a widely spoken but low-resource language.*

## Ce que contient le dépôt

| Dossier | Rôle |
|---|---|
| `services/kalam_studio/` | **Kalam Studio** : import de vidéos et d'audios (yt-dlp, FFmpeg), transcription Whisper, révision humaine, lexique arabe ↔ latin, exports de sous-titres SRT |
| `services/kalam_dev.py` | API FastAPI de développement (port 5080), protégée par jeton |
| `services/static/kalam.html` | Interface web de révision |
| `scripts/` | Construction du corpus et du vocabulaire, OCR, recherche RAG, reconstruction de l'index FAISS (CPU ou GPU sur Colab) |
| `tests/` | Tests pytest |

## Démarrer

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env             # puis adapter les valeurs
uvicorn services.kalam_dev:app --host 127.0.0.1 --port 5080
```

FFmpeg doit être installé et accessible dans le PATH pour l'import de médias.

```bash
pytest -q
```

Certains tests sont ignorés sous Windows (verrou `fcntl`, propre à Linux) ou sans FFmpeg.

## Données

**Le dépôt ne contient aucune donnée.** Les sources utilisées pour construire le corpus (lexiques, textes, enregistrements) appartiennent à leurs ayants droit et ne sont pas redistribuées ici. Voir [DATA.md](DATA.md).

Les scripts lisent les données dans le dossier indiqué par la variable `KALAM_BASE`.

## Contribuer

Les contributions sont bienvenues, en particulier de la part de locuteurs de l'arabe tchadien : relecture de transcriptions, corrections du lexique, tests, documentation. Ouvrez une *issue* ou une *pull request*.

## Licence

Code sous licence [MIT](LICENSE).
