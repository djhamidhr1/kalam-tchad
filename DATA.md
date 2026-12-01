# Données

Ce dépôt ne distribue **que du code** et des index de métadonnées (URL uniquement, sans contenu textuel ou audio).

Kalam Tchad a été développé avec des ressources publiées par des tiers. Chacune reste soumise à sa propre licence. Pour reconstruire un corpus, procurez-vous ces ressources auprès de leurs éditeurs et respectez leurs conditions.

| Ressource | Éditeur | Licence |
|---|---|---|
| Lexiques arabe tchadien ↔ français / anglais, dictionnaire visuel | SIL Tchad | Voir SIL |
| Texte biblique en arabe tchadien | SIL / éditeurs de la traduction | Voir éditeur |
| Enregistrements audio de la Bible | Faith Comes By Hearing | Voir éditeur |
| Ouvrages de référence (Pommerol, Carbou…) | Leurs éditeurs respectifs | Voir éditeur |
| **TWB Voice 1.0 — Shuwa Arabic (`shu`)** : 12,5 h de parole lue, transcrite et validée par des locuteurs natifs (région du Lac Tchad, Nigéria). Accès sur demande. | CLEAR Global | CC BY-NC 4.0 |

Pour télécharger TWB Voice :

```bash
# 1. Accepter les termes sur https://huggingface.co/datasets/CLEAR-Global/TWB-Voice-dataset-access-terms
# 2. Générer un token sur https://huggingface.co/settings/tokens
export HF_TOKEN=hf_...
python scripts/download_twb_voice.py
```

## Structure attendue

```
$KALAM_BASE/
├── corpus.jsonl          # un segment JSON par ligne
├── data/                 # sources brutes et dérivées
└── index/                # index FAISS généré par scripts/rebuild_index_fast.py
```
