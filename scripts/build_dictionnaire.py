"""
build_dictionnaire.py
Genere un dictionnaire structure par categories depuis TOUTES les sources vocabulaire.
Sortie : data/dictionnaire_complet.md + data/dictionnaire_complet.json
"""

import csv, json, re, unicodedata
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).parent
VOCAB_DIR = BASE / "data" / "02-vocabulaire"
OUT_MD = BASE / "data" / "dictionnaire_complet.md"
OUT_JSON = BASE / "data" / "dictionnaire_complet.json"

CATEGORIES_KEYWORDS = {
    "Alphabet & Nombres": [
        "alphabet", "lettre", "chiffre", "nombre", "numero",
        "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
        "onze", "douze", "treize", "quatorze", "quinze", "seize", "vingt", "trente",
        "quarante", "cinquante", "cent", "mille", "million", "milliard",
        "premier", "deuxieme", "troisieme", "quatrieme", "cinquieme", "dixieme",
        "moitie", "quart", "tiers", "demi", "double", "triple",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "hundred", "thousand", "half", "quarter", "number", "count",
    ],
    "Jours & Temps": [
        "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
        "janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
        "septembre", "octobre", "novembre", "decembre",
        "jour", "semaine", "mois", "annee", "heure", "minute", "seconde",
        "matin", "soir", "nuit", "midi", "aube", "crepuscule", "apres-midi",
        "hier", "demain", "maintenant", "toujours", "jamais", "souvent", "parfois",
        "saison", "temps", "moment", "epoque", "siecle", "tot", "tard",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "morning", "evening", "night", "today", "tomorrow", "yesterday",
        "week", "month", "year", "hour", "time", "season", "day", "dawn",
    ],
    "Famille & Relations": [
        "pere", "mere", "frere", "soeur", "fils", "fille", "oncle", "tante",
        "cousin", "cousine", "grand-pere", "grand-mere", "petit-fils", "petite-fille",
        "epoux", "epouse", "mari", "femme", "enfant", "bebe", "nourrisson",
        "neveu", "niece", "gendre", "bru", "belle-mere", "beau-pere",
        "famille", "parent", "ami", "amie", "voisin", "voisine",
        "orphelin", "veuf", "veuve", "celibataire",
        "mariage", "divorce", "fiance", "fiancee", "jumeau", "jumelle",
        "aine", "cadet", "benjamin", "adoption", "parrain", "marraine",
        "father", "mother", "brother", "sister", "son", "daughter", "uncle", "aunt",
        "cousin", "wife", "husband", "child", "baby", "family", "friend", "neighbor",
        "orphan", "widow", "twin", "wedding", "marriage", "divorce",
    ],
    "Corps humain": [
        "tete", "oeil", "yeux", "nez", "bouche", "oreille", "dent", "langue",
        "cou", "bras", "main", "doigt", "ongle", "poitrine", "ventre", "dos",
        "jambe", "pied", "genou", "coude", "epaule", "poignet", "cheville",
        "coeur", "foie", "poumon", "rein", "estomac", "intestin", "cerveau",
        "os", "sang", "peau", "cheveu", "cheveux", "barbe", "moustache", "sourcil",
        "front", "joue", "menton", "gorge", "hanche", "cuisse", "orteil",
        "aisselle", "nombril", "talon", "pancreas", "rate", "veine", "artere",
        "muscle", "nerf", "crane", "colonne", "cote", "machoire", "gencive",
        "salive", "sueur", "larme", "urine", "sein", "nuque",
        "head", "eye", "nose", "mouth", "ear", "tooth", "tongue", "neck",
        "arm", "hand", "finger", "nail", "chest", "belly", "back", "leg",
        "foot", "knee", "elbow", "shoulder", "heart", "liver", "lung", "kidney",
        "brain", "bone", "blood", "skin", "hair", "beard", "throat",
        "armpit", "navel", "heel", "pancreas", "spleen", "vein",
    ],
    "Animaux": [
        "chien", "chat", "cheval", "ane", "chameau", "dromadaire",
        "vache", "boeuf", "taureau", "mouton", "belier", "agneau",
        "chevre", "bouc", "poule", "coq", "poussin", "canard",
        "oiseau", "poisson", "serpent", "lion", "leopard", "panthere",
        "elephant", "gazelle", "girafe", "singe", "gorille",
        "souris", "rat", "lapin", "lievre", "tortue", "cameleon",
        "scorpion", "araignee", "mouche", "moustique", "fourmi",
        "abeille", "guepe", "papillon", "sauterelle", "criquet",
        "lezard", "crocodile", "hippopotame", "hyene", "chacal",
        "autruche", "herisson", "gecko", "tique", "pou",
        "cafard", "pigeon", "corbeau", "vautour", "aigle", "faucon",
        "grenouille", "crapaud", "scarabee", "ver", "sangsue",
        "termite", "chenille", "hibou", "chauve-souris", "cigogne",
        "perroquet", "pintade", "perdrix", "caille",
        "dog", "cat", "horse", "donkey", "camel", "cow", "ox", "bull",
        "sheep", "ram", "lamb", "goat", "chicken", "rooster", "duck",
        "bird", "fish", "snake", "lion", "elephant", "monkey",
        "mouse", "rat", "rabbit", "turtle", "scorpion", "spider",
        "fly", "mosquito", "ant", "bee", "butterfly", "lizard",
        "crocodile", "hippopotamus", "hyena", "frog", "worm",
        "gecko", "tick", "louse", "cockroach", "cricket",
    ],
    "Nourriture & Boissons": [
        "eau", "lait", "the", "cafe", "jus", "biere", "vin", "alcool",
        "pain", "riz", "viande", "poisson", "fruit", "legume",
        "sel", "sucre", "huile", "beurre", "farine", "miel",
        "oeuf", "sauce", "bouillie", "galette", "couscous", "pate",
        "mangue", "datte", "citron", "orange", "banane", "goyave", "papaye",
        "arachide", "sesame", "oignon", "tomate", "piment", "poivre",
        "gombo", "aubergine", "haricot", "petit pois", "chou",
        "nourriture", "repas", "petit-dejeuner", "dejeuner", "diner", "souper",
        "boire", "manger", "cuisiner", "cuire", "griller", "frire", "bouillir",
        "boulette", "patate", "igname", "manioc", "taro",
        "mil", "sorgho", "mais", "ble", "melon", "pasteque",
        "vinaigre", "soupe", "ragout", "brochette",
        "water", "milk", "tea", "coffee", "bread", "rice", "meat", "fish",
        "fruit", "vegetable", "salt", "sugar", "oil", "butter", "flour",
        "honey", "egg", "sauce", "porridge", "food", "meal",
        "mango", "date", "lemon", "banana", "peanut", "onion", "tomato",
        "pepper", "drink", "eat", "cook", "supper",
    ],
    "Maison & Objets": [
        "maison", "porte", "fenetre", "mur", "toit", "chambre", "cuisine",
        "cour", "lit", "chaise", "table", "assiette", "verre", "couteau",
        "cuillere", "fourchette", "marmite", "seau", "corde", "natte",
        "lampe", "bougie", "cle", "serrure", "miroir", "balai", "savon",
        "drap", "oreiller", "couverture", "rideau", "armoire", "etagere",
        "mortier", "pilon", "calebasse", "gourde", "panier", "bidon",
        "tapis", "tabouret", "banc", "coffre", "pot", "jarre",
        "house", "door", "window", "wall", "roof", "room", "bed", "chair",
        "table", "plate", "glass", "knife", "spoon", "fork", "pot",
        "bucket", "rope", "mat", "lamp", "candle", "key", "lock",
        "mirror", "broom", "soap", "pillow", "blanket", "basket",
    ],
    "Nature & Environnement": [
        "soleil", "lune", "etoile", "ciel", "terre", "pluie", "vent",
        "nuage", "tonnerre", "eclair", "foudre",
        "fleuve", "riviere", "lac", "mer", "ocean", "source", "puits",
        "montagne", "colline", "vallee", "plaine", "desert",
        "foret", "brousse", "savane", "champ", "jardin",
        "arbre", "herbe", "fleur", "feuille", "racine", "branche", "tronc",
        "graine", "epine", "ecorce",
        "sable", "pierre", "rocher", "caillou", "gravier",
        "boue", "poussiere", "argile",
        "feu", "fumee", "cendre", "charbon", "bois",
        "ombre", "lumiere", "chaleur", "froid",
        "inondation", "secheresse", "orage", "arc-en-ciel",
        "sun", "moon", "star", "sky", "earth", "rain", "wind", "cloud",
        "thunder", "lightning", "river", "lake", "sea", "ocean", "well",
        "mountain", "hill", "valley", "desert", "forest", "field", "garden",
        "tree", "grass", "flower", "leaf", "root", "branch", "seed",
        "sand", "stone", "rock", "dust", "mud", "clay",
        "fire", "smoke", "ash", "coal", "wood", "shadow", "light",
    ],
    "Vetements & Parure": [
        "vetement", "pantalon", "chemise", "robe", "jupe", "boubou",
        "chaussure", "sandale", "chapeau", "turban", "voile", "foulard",
        "ceinture", "collier", "bracelet", "bague", "boucle",
        "tissu", "coton", "soie", "laine", "cuir",
        "aiguille", "fil", "coudre", "teindre", "laver",
        "cloth", "clothing", "trousers", "shirt", "dress", "shoe",
        "sandal", "hat", "turban", "belt", "necklace", "bracelet", "ring",
        "fabric", "cotton", "leather", "needle", "thread", "sew",
    ],
    "Sante & Maladie": [
        "maladie", "fievre", "douleur", "mal", "medicament", "remede",
        "hopital", "medecin", "infirmier", "pharmacie",
        "guerir", "soigner", "blesser", "blessure",
        "toux", "rhume", "grippe", "paludisme", "malaria",
        "diarrhee", "vomissement", "nausee",
        "piqure", "cicatrice", "enflure", "infection", "plaie",
        "aveugle", "sourd", "muet", "boiteux", "paralysie",
        "sterile", "enceinte", "grossesse", "accouchement",
        "vaccin", "injection", "comprime",
        "disease", "illness", "fever", "pain", "medicine", "hospital",
        "doctor", "nurse", "heal", "cure", "wound", "cough", "cold",
        "malaria", "blind", "deaf", "mute", "pregnant", "birth",
    ],
    "Couleurs": [
        "rouge", "bleu", "vert", "jaune", "blanc", "noir",
        "rose", "gris", "marron", "brun", "orange", "violet", "pourpre",
        "couleur", "colore", "teinte", "clair", "fonce", "sombre",
        "red", "blue", "green", "yellow", "white", "black",
        "pink", "gray", "grey", "brown", "purple", "color", "dark", "light",
    ],
    "Metiers & Activites": [
        "cultivateur", "agriculteur", "paysan", "berger", "pasteur",
        "forgeron", "potier", "tisserand", "pecheur", "chasseur",
        "commercant", "marchand", "vendeur", "acheteur",
        "boucher", "tailleur", "macons", "menuisier", "charpentier",
        "enseignant", "maitre", "professeur", "eleve", "etudiant",
        "imam", "chef", "roi", "reine", "sultan", "gouverneur",
        "juge", "avocat", "soldat", "garde", "policier",
        "esclave", "serviteur", "servante",
        "travail", "metier", "profession",
        "farmer", "shepherd", "blacksmith", "fisherman", "hunter",
        "merchant", "trader", "butcher", "tailor", "teacher",
        "student", "chief", "king", "queen", "judge", "soldier",
        "slave", "servant", "work", "job",
    ],
    "Religion & Spiritualite": [
        "dieu", "allah", "seigneur", "createur",
        "priere", "prier", "adorer", "louer",
        "mosquee", "eglise", "temple",
        "bible", "coran", "evangile", "verset", "sourate",
        "prophete", "apotre", "ange", "demon", "diable", "satan",
        "paradis", "enfer", "jugement",
        "jeune", "ramadan", "careme", "aumone", "charite",
        "pelerinage", "foi", "croyance", "peche", "pardon",
        "benediction", "malediction", "saint", "sacre",
        "bapteme", "circoncision", "enterrement", "funerailles",
        "god", "lord", "prayer", "pray", "worship", "mosque", "church",
        "bible", "quran", "prophet", "angel", "demon", "devil",
        "heaven", "paradise", "hell", "sin", "forgiveness",
        "faith", "fasting", "pilgrimage", "blessing", "holy",
    ],
    "Salutations & Expressions": [
        "bonjour", "bonsoir", "bonne nuit", "au revoir", "adieu",
        "merci", "pardon", "excuse", "desole", "bienvenue",
        "comment", "pourquoi", "quand", "ou", "qui", "quoi", "combien",
        "oui", "non", "peut-etre",
        "assez", "beaucoup", "peu", "tres", "trop",
        "salam", "salut", "paix",
        "felicitations", "condoleances", "bravo",
        "prends courage", "bon voyage", "bon appetit",
        "hello", "goodbye", "thanks", "thank you", "sorry", "welcome",
        "yes", "no", "maybe", "please",
    ],
    "Ecole & Savoir": [
        "ecole", "classe", "livre", "cahier", "stylo", "crayon",
        "papier", "tableau", "craie", "encre", "gomme", "regle",
        "lire", "ecrire", "compter", "calculer", "apprendre", "enseigner",
        "lecon", "exercice", "examen", "diplome", "etude",
        "savant", "sage", "intelligent", "ignorant", "connaissance",
        "school", "class", "book", "pencil", "paper", "read", "write",
        "learn", "teach", "lesson", "exam", "study", "knowledge", "wise",
    ],
    "Commerce & Argent": [
        "argent", "monnaie", "prix", "cher", "bon marche",
        "acheter", "vendre", "payer", "dette", "credit",
        "marche", "boutique", "magasin", "commerce",
        "profit", "perte", "gain", "benefice",
        "peser", "mesurer", "balance",
        "money", "coin", "price", "buy", "sell", "pay",
        "market", "shop", "store", "trade", "debt", "profit",
    ],
    "Transport & Deplacement": [
        "voiture", "camion", "velo", "moto", "avion", "bateau", "pirogue",
        "route", "chemin", "sentier", "pont", "carrefour",
        "marcher", "courir", "voyager", "partir", "arriver", "revenir",
        "monter", "descendre", "traverser", "porter", "transporter",
        "car", "truck", "bicycle", "motorcycle", "airplane", "boat",
        "road", "path", "bridge", "walk", "run", "travel", "go", "come",
    ],
    "Guerre & Conflit": [
        "guerre", "paix", "armee", "soldat", "arme", "fusil",
        "epee", "lance", "fleche", "bouclier",
        "combattre", "tuer", "mourir", "vaincre", "fuir",
        "ennemi", "prisonnier", "victoire", "defaite",
        "war", "peace", "army", "weapon", "gun", "sword",
        "spear", "arrow", "shield", "fight", "kill", "die",
        "enemy", "prisoner", "victory", "defeat",
    ],
}

CAT_ORDER = [
    "Alphabet & Nombres", "Jours & Temps", "Couleurs",
    "Salutations & Expressions", "Famille & Relations",
    "Corps humain", "Animaux", "Nourriture & Boissons",
    "Vetements & Parure", "Maison & Objets", "Nature & Environnement",
    "Sante & Maladie", "Ecole & Savoir", "Commerce & Argent",
    "Transport & Deplacement", "Metiers & Activites",
    "Religion & Spiritualite", "Guerre & Conflit",
    "Verbes", "Adjectifs", "Adverbes", "Expressions",
    "Noms divers", "Grammaire", "Autres"
]


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = re.sub(r"[̀-ͯ]", "", text)
    text = text.replace("-", " ").replace("'", "").strip()
    return text


def categorize(french, english, grammar):
    fr_norm = normalize(french) if french else ""
    en_norm = normalize(english) if english else ""
    fr_words = set(fr_norm.split())
    en_words = set(en_norm.split())

    for cat_name, keywords in CATEGORIES_KEYWORDS.items():
        for kw in keywords:
            kw_norm = normalize(kw)
            if kw_norm in fr_words or kw_norm in en_words:
                return cat_name
            if len(kw_norm) > 4 and (kw_norm in fr_norm or kw_norm in en_norm):
                return cat_name

    g = grammar.lower().strip() if grammar else ""
    if g.startswith("v.") or g in ("vt.", "vi.", "vt", "vi"):
        return "Verbes"
    if g.startswith("adj"):
        return "Adjectifs"
    if g.startswith("adv"):
        return "Adverbes"
    if "expr" in g or "inter" in g or "excl" in g:
        return "Expressions"
    if g.startswith("n.") or g.startswith("n ") or g == "n":
        return "Noms divers"
    if g.startswith("prep") or g.startswith("conj") or g.startswith("pron"):
        return "Grammaire"

    return "Autres"


def clean_english(en):
    if not en:
        return ""
    en = re.sub(r"\s*\*?pl:\*?\*?\s*\*?\*?\w+\*?\*?.*$", "", en)
    en = re.sub(r"\s+[A-Z+0-9@/*<=>#{}()]{3,}\s*", " ", en)
    en = re.sub(r"\s+n$", "", en)
    en = re.sub(r"\s+", " ", en).strip()
    return en


def main():
    entries = {}

    # 1. CSV principal — OCR enrichi en priorite, sinon original
    csv_ocr = VOCAB_DIR / "dictionnaire_kalam_tchad_ocr.csv"
    csv_orig = VOCAB_DIR / "dictionnaire_kalam_tchad.csv"
    csv_path = csv_ocr if csv_ocr.exists() else csv_orig
    if csv_path.exists():
        with open(csv_path, encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                ph = row.get("﻿Phonétique SHU", row.get("Phonétique SHU", "")).strip()
                if not ph:
                    continue
                key = ph.lower()
                entries[key] = {
                    "phonetic": ph,
                    "arabic": row.get("Arabe Tchadien", "").strip(),
                    "french": row.get("Français", "").strip(),
                    "english": clean_english(row.get("Anglais", "").strip()),
                    "grammar": row.get("Grammaire", "").strip(),
                }

    # 2. Vocabulaire FR JSONL
    vocab_fr = VOCAB_DIR / "vocabulaire.jsonl"
    if vocab_fr.exists():
        with open(vocab_fr, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ph = d.get("phonetic", "").strip()
                if not ph:
                    continue
                key = ph.lower()
                if key not in entries:
                    entries[key] = {
                        "phonetic": ph, "arabic": "",
                        "french": d.get("french", "").strip(),
                        "english": "", "grammar": d.get("grammar", "").strip(),
                    }
                else:
                    if not entries[key]["french"] and d.get("french"):
                        entries[key]["french"] = d["french"].strip()
                    if not entries[key]["grammar"] and d.get("grammar"):
                        entries[key]["grammar"] = d["grammar"].strip()

    # 3. Vocabulaire EN JSONL
    vocab_en = VOCAB_DIR / "vocabulaire_en.jsonl"
    if vocab_en.exists():
        with open(vocab_en, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ph = d.get("phonetic", "").strip()
                if not ph:
                    continue
                key = ph.lower()
                en = clean_english(d.get("english", "").strip())
                if key not in entries:
                    entries[key] = {
                        "phonetic": ph, "arabic": "",
                        "french": "", "english": en,
                        "grammar": d.get("grammar", "").strip(),
                    }
                else:
                    if not entries[key]["english"] and en:
                        entries[key]["english"] = en

    # 4. PHONETIQUE_COMPLET (type=vocabulaire)
    phon_path = VOCAB_DIR / "PHONETIQUE_COMPLET.jsonl"
    if phon_path.exists():
        with open(phon_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("type") != "vocabulaire":
                    continue
                ph = d.get("phonetic", "").strip()
                if not ph:
                    continue
                key = ph.lower()
                if key not in entries:
                    entries[key] = {
                        "phonetic": ph, "arabic": "",
                        "french": d.get("french", "").strip(),
                        "english": d.get("english", "").strip(),
                        "grammar": d.get("grammar", "").strip(),
                    }

    # Categoriser
    categorized = defaultdict(list)
    for key in sorted(entries.keys()):
        e = entries[key]
        if not e["french"] and not e["english"]:
            continue
        cat = categorize(e["french"], e["english"], e["grammar"])
        categorized[cat].append(e)

    # 5. Charger mots du corpus (extraits par extract_corpus_words.py)
    corpus_words = []
    corpus_words_path = VOCAB_DIR / "corpus_words.jsonl"
    if corpus_words_path.exists():
        with open(corpus_words_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ph = d.get("phonetic", "").strip()
                if not ph or ph.lower() in entries:
                    continue
                freq = d.get("frequency", 0)
                if freq < 5:
                    continue
                corpus_words.append({
                    "phonetic": ph,
                    "arabic": "",
                    "french": "",
                    "english": "",
                    "grammar": "",
                    "frequency": freq,
                })

    # Trier corpus_words par lettre initiale
    corpus_by_letter = defaultdict(list)
    for w in corpus_words:
        letter = w["phonetic"][0].upper() if w["phonetic"] else "?"
        corpus_by_letter[letter].append(w)

    # Generer MD
    total_structured = sum(len(v) for v in categorized.values())
    total_corpus = len(corpus_words)
    total = total_structured + total_corpus
    lines = []
    lines.append("# Dictionnaire Arabe Tchadien (Shuwa) - Kalam Tchad IA")
    lines.append("")
    lines.append(f"> **{total} mots** au total")
    lines.append(f"> - {total_structured} mots traduits (FR/EN) classes en {len(categorized)} categories")
    lines.append(f"> - {total_corpus} mots du corpus (phonetique, freq 5+)")
    lines.append("> Sources : SIL Lexique FR 2021 + EN 2016 + Dict Visuel 2013 + Bible SHU + Transcriptions audio + NMT + Film JESUS")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Table des matieres
    lines.append("## Table des matieres")
    lines.append("")
    lines.append("### Partie 1 — Mots traduits par categorie")
    lines.append("")
    for cat in CAT_ORDER:
        if cat in categorized:
            anchor = re.sub(r"[^a-z0-9-]", "", cat.lower().replace(" & ", "--").replace(" ", "-"))
            lines.append(f"- [{cat}](#{anchor}) ({len(categorized[cat])} mots)")
    lines.append("")
    if corpus_words:
        lines.append("### Partie 2 — Tous les mots du corpus (A-Z)")
        lines.append("")
        for letter in sorted(corpus_by_letter.keys()):
            count = len(corpus_by_letter[letter])
            lines.append(f"- [Lettre {letter}](#lettre-{letter.lower()}) ({count} mots)")
    lines.append("")
    lines.append("---")
    lines.append("")

    # PARTIE 1 : Categories
    lines.append("# Partie 1 — Mots traduits par categorie")
    lines.append("")
    for cat in CAT_ORDER:
        if cat not in categorized:
            continue
        words = categorized[cat]
        lines.append(f"## {cat}")
        lines.append("")
        lines.append("| Francais | Phonetique | Arabe | Anglais | Type |")
        lines.append("|:---------|:-----------|:-----:|:--------|:-----|")
        for w in words:
            fr = (w["french"] or "").replace("|", "/")
            ph = (w["phonetic"] or "").replace("|", "/")
            ar = (w["arabic"] or "").replace("|", "/")
            en = (w["english"] or "").replace("|", "/")
            gr = (w["grammar"] or "").replace("|", "/")
            lines.append(f"| {fr} | **{ph}** | {ar} | {en} | {gr} |")
        lines.append("")

    # PARTIE 2 : Mots du corpus A-Z
    if corpus_words:
        lines.append("---")
        lines.append("")
        lines.append("# Partie 2 — Tous les mots du corpus (A-Z)")
        lines.append("")
        lines.append(f"> {total_corpus} mots extraits de 211 984 segments (Bible, transcriptions, NMT, film)")
        lines.append("> Tries par lettre initiale, avec frequence d'apparition")
        lines.append("")
        for letter in sorted(corpus_by_letter.keys()):
            words = sorted(corpus_by_letter[letter], key=lambda w: -w["frequency"])
            lines.append(f"## Lettre {letter}")
            lines.append("")
            lines.append("| Phonetique | Freq | Francais | Arabe | Anglais |")
            lines.append("|:-----------|-----:|:---------|:-----:|:--------|")
            for w in words:
                ph = w["phonetic"].replace("|", "/")
                freq = w["frequency"]
                lines.append(f"| **{ph}** | {freq} |  |  |  |")
            lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Generer JSON
    json_data = {
        "title": "Dictionnaire Arabe Tchadien (Shuwa)",
        "total_words": total,
        "structured_words": total_structured,
        "corpus_words": total_corpus,
        "categories_count": len(categorized),
        "sources": [
            "SIL Lexique FR 2021", "SIL Lexique EN 2016", "Dictionnaire Visuel 2013",
            "Bible SHU (31022 versets)", "Transcriptions audio (9174 fichiers)",
            "NMT FR-Arabe tchadien", "Film JESUS"
        ],
        "categories": {},
        "corpus_alphabetical": {}
    }
    for cat in CAT_ORDER:
        if cat not in categorized:
            continue
        json_data["categories"][cat] = categorized[cat]

    for letter in sorted(corpus_by_letter.keys()):
        json_data["corpus_alphabetical"][letter] = sorted(
            corpus_by_letter[letter], key=lambda w: -w["frequency"]
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    # Stats
    print(f"Dictionnaire genere : {total} mots total")
    print(f"  Partie 1 : {total_structured} mots traduits en {len(categorized)} categories")
    print(f"  Partie 2 : {total_corpus} mots corpus (A-Z)")
    print(f"  MD  : {OUT_MD} ({OUT_MD.stat().st_size / 1024 / 1024:.1f} Mo)")
    print(f"  JSON: {OUT_JSON} ({OUT_JSON.stat().st_size / 1024 / 1024:.1f} Mo)")
    print()
    for cat in CAT_ORDER:
        if cat in categorized:
            print(f"  {len(categorized[cat]):>5}  {cat}")
    if corpus_words:
        print(f"\n  Lettres corpus : {len(corpus_by_letter)}")
        for letter in sorted(corpus_by_letter.keys()):
            print(f"  {len(corpus_by_letter[letter]):>5}  {letter}")


if __name__ == "__main__":
    main()
