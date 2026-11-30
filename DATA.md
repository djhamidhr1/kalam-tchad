# Données

Ce dépôt ne distribue **que du code**. Aucune des données ci-dessous n'est incluse.

Kalam Tchad a été développé avec des ressources publiées par des tiers. Chacune reste soumise à sa propre licence. Pour reconstruire un corpus, procurez-vous ces ressources auprès de leurs éditeurs et respectez leurs conditions.

| Ressource | Éditeur |
|---|---|
| Lexiques arabe tchadien ↔ français / anglais, dictionnaire visuel | SIL Tchad |
| Texte biblique en arabe tchadien | SIL / éditeurs de la traduction |
| Enregistrements audio de la Bible | Faith Comes By Hearing |
| Ouvrages de référence (Pommerol, Carbou…) | Leurs éditeurs respectifs |

Une demande d'autorisation de redistribution est en cours. Si elle aboutit, un jeu de données sera publié séparément avec sa propre licence.

## Structure attendue

```
$KALAM_BASE/
├── corpus.jsonl          # un segment JSON par ligne
├── data/                 # sources brutes et dérivées
└── index/                # index FAISS généré par scripts/rebuild_index_fast.py
```
