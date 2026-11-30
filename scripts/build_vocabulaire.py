"""
Parse SIL Lexique FR (arabe tchadien → français) and Dict Visuel
to build a structured vocabulary JSONL with phonetic transcriptions.

Output: data/vocabulaire.jsonl
Fields: {"phonetic": "...", "french": "...", "grammar": "...", "source": "..."}
"""
import os
import re
import json
import hashlib
from pathlib import Path

GRAMMAR_ABBREVS = [
    "v.tr.", "v.i.", "v.aux.",
    "n.m.", "n.f.", "n.pl.", "n.coll.", "n.",
    "adj.", "adv.", "art.", "conj.", "prép.",
    "num.", "pron.", "interj.", "interg.",
    "expr.", "part.", "neg.",
]

GRAMMAR_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in GRAMMAR_ABBREVS) + r")\s+"
)


def make_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:24]


SKIP_INTRO = {
    "sg", "pl", "dl", "f", "var", "impr", "inacc", "abr", "description",
}

LATIN_WORD = re.compile(
    r"^([a-zʼʻʾʿ’’éèêëàâôûîïüùç][a-zʼʻʾʿ’’éèêëàâôûîïüùç\-]*)"
    r"(\d?)\b",
    re.IGNORECASE,
)


def parse_lexique_fr(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    entries = []
    seen = set()

    # Skip everything before the actual dictionary entries (page 15+)
    marker = "## Page 15"
    idx = text.find(marker)
    if idx == -1:
        marker = "## Page 14"
        idx = text.find(marker)
    if idx > 0:
        text = text[idx:]

    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if not line or line.startswith("##") or line.startswith("---"):
            i += 1
            continue

        block = line
        lookahead = 1
        while lookahead <= 4 and i + lookahead < len(lines):
            next_line = lines[i + lookahead].strip()
            if not next_line or next_line.startswith("##") or next_line.startswith("---"):
                break
            block += " " + next_line
            if GRAMMAR_PATTERN.search(block):
                break
            lookahead += 1

        match = GRAMMAR_PATTERN.search(block)
        if match:
            grammar = match.group(1)
            before_grammar = block[:match.start()].strip()
            after_grammar = block[match.end():].strip()

            # Extract the first Latin-script word as phonetic
            first_word_match = LATIN_WORD.match(before_grammar)
            if first_word_match:
                phonetic = first_word_match.group(1).strip()

                # Skip abbreviation table entries
                if phonetic.lower() in SKIP_INTRO:
                    i += lookahead + 1
                    continue

                french = after_grammar
                french = re.sub(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+", "", french)
                french = re.sub(r"[ً-ٕ]", "", french)
                french = re.sub(r"\s+", " ", french).strip()
                french = french.strip(".,;: ")

                if phonetic and french and len(phonetic) >= 2:
                    key = f"{phonetic}|{french}"
                    if key not in seen:
                        seen.add(key)
                        entries.append({
                            "id": make_id(key),
                            "phonetic": phonetic,
                            "french": french,
                            "grammar": grammar,
                            "source": "lexique_fr_2021",
                        })

            i += lookahead + 1
        else:
            i += 1

    return entries


def parse_dict_visuel(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    entries = []
    seen = set()

    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if not line or line.startswith("##") or line.startswith("---"):
            i += 1
            continue

        if i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            is_french = bool(re.match(
                r"^[a-zA-Zéèêëàâô"
                r"ûîïüùçÉÈ"
                r"ÊËÀÂÔÛÎÏ"
                r"ÜÙÇ'\s\-,()]+$", line
            ))
            is_phonetic = bool(
                re.match(r"^[a-zA-Zʼʻ'’\s\-]+$", next_line)
                and len(next_line) <= 40
                and next_line
            )

            if is_french and is_phonetic and len(line) >= 2 and len(next_line) >= 2:
                french = line.strip()
                phonetic = next_line.strip()

                skip_words = [
                    "dictionnaire", "visuel", "avant", "propos", "association",
                    "titre", "lettres", "comme", "prononce", "jamais", "toujours",
                    "exemple", "page", "arabe", "tchadien", "gisset", "moursal",
                    "murhaakt", "ambirbite", "wileed", "ganda",
                ]
                if not any(w in french.lower() for w in skip_words):
                    key = f"{phonetic}|{french}"
                    if key not in seen:
                        seen.add(key)
                        entries.append({
                            "id": make_id(key),
                            "phonetic": phonetic,
                            "french": french,
                            "grammar": "",
                            "source": "dict_visuel_2013",
                        })
                i += 2
                continue

        i += 1

    return entries


def main():
    base = Path(os.environ.get("KALAM_BASE", "."))
    training = base / "data" / "training"

    print("=== Parsing Lexique FR 2021 ===")
    lex_entries = parse_lexique_fr(str(training / "SHU_Lexique_arabe_francais_11e_2021.md"))
    print(f"  -> {len(lex_entries)} entrees extraites")

    print("\n=== Parsing Dictionnaire Visuel 2013 ===")
    vis_entries = parse_dict_visuel(str(training / "SHU_Dict_Visuel_4e_2013.md"))
    print(f"  -> {len(vis_entries)} entrees extraites")

    all_entries = lex_entries + vis_entries
    seen = set()
    unique = []
    for e in all_entries:
        key = f"{e['phonetic'].lower()}|{e['french'].lower()}"
        if key not in seen:
            seen.add(key)
            unique.append(e)

    output = base / "data" / "vocabulaire.jsonl"
    with open(output, "w", encoding="utf-8") as f:
        for entry in unique:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\n=== TOTAL: {len(unique)} entrees uniques -> {output} ===")

    sources = {}
    grammars = {}
    for e in unique:
        sources[e["source"]] = sources.get(e["source"], 0) + 1
        if e["grammar"]:
            grammars[e["grammar"]] = grammars.get(e["grammar"], 0) + 1

    print("\nPar source:")
    for s, c in sorted(sources.items()):
        print(f"  {s}: {c}")
    print("\nPar categorie grammaticale:")
    for g, c in sorted(grammars.items(), key=lambda x: -x[1])[:15]:
        print(f"  {g} {c}")

    print("\n=== Echantillon (10 premieres entrees) ===")
    for e in unique[:10]:
        print(f"  {e['phonetic']:20s} | {e['grammar']:6s} | {e['french']}")

    print(f"\n=== Echantillon (10 dernieres entrees) ===")
    for e in unique[-10:]:
        print(f"  {e['phonetic']:20s} | {e['grammar']:6s} | {e['french']}")


def export_rag_segments(vocab_path: str, output_path: str) -> int:
    """Convert vocabulary entries to RAG-friendly text segments."""
    segments = []
    seen_ids = set()

    with open(vocab_path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            phonetic = entry["phonetic"]
            french = entry["french"]
            grammar = entry.get("grammar", "")
            source = entry["source"]

            gram_label = ""
            gram_map = {
                "v.tr.": "verbe transitif",
                "v.i.": "verbe intransitif",
                "n.m.": "nom masculin",
                "n.f.": "nom féminin",
                "n.pl.": "nom pluriel",
                "n.coll.": "nom collectif",
                "n.": "nom",
                "adj.": "adjectif",
                "adv.": "adverbe",
                "conj.": "conjonction",
                "prép.": "préposition",
                "num.": "numéral",
                "pron.": "pronom",
                "interj.": "interjection",
                "expr.": "expression",
            }
            if grammar:
                gram_label = gram_map.get(grammar, grammar)

            text = f"{phonetic} = {french}"
            if gram_label:
                text += f" ({gram_label})"
            text += f". Prononciation en arabe tchadien : {phonetic}."

            seg_id = make_id(f"vocab_{phonetic}_{french}")
            if seg_id not in seen_ids:
                seen_ids.add(seg_id)
                segments.append({
                    "id": seg_id,
                    "text": text,
                    "source": f"vocabulaire_{source}",
                })

    with open(output_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(json.dumps(seg, ensure_ascii=False) + "\n")

    return len(segments)


def merge_into_corpus(vocab_segments_path: str, corpus_path: str) -> tuple[int, int]:
    """Merge vocabulary segments into the main corpus."""
    existing_ids = set()
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            existing_ids.add(entry["id"])

    new_count = 0
    with open(vocab_segments_path, encoding="utf-8") as src:
        with open(corpus_path, "a", encoding="utf-8") as dst:
            for line in src:
                entry = json.loads(line)
                if entry["id"] not in existing_ids:
                    dst.write(line)
                    new_count += 1

    total = len(existing_ids) + new_count
    return new_count, total


if __name__ == "__main__":
    main()

    base = Path(os.environ.get("KALAM_BASE", "."))
    vocab_path = str(base / "data" / "vocabulaire.jsonl")
    segments_path = str(base / "data" / "vocab_segments.jsonl")
    corpus_path = str(base / "corpus.jsonl")

    print("\n=== Export segments RAG ===")
    n_segs = export_rag_segments(vocab_path, segments_path)
    print(f"  -> {n_segs} segments RAG generes dans {segments_path}")

    print("\n=== Fusion dans corpus.jsonl ===")
    new, total = merge_into_corpus(segments_path, corpus_path)
    print(f"  -> {new} nouveaux segments ajoutes")
    print(f"  -> corpus.jsonl total: {total} segments")
