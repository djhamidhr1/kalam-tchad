"""
Parse SIL Chadian Arabic-English Lexicon (10th ed, 2016)
to extract English translations and merge with existing vocabulary.

Input: data/training/SHU_Lexique_arabe_anglais_10e_2016_full.md
Output: data/vocabulaire_en.jsonl (structured entries with English)
        data/vocab_en_segments.jsonl (RAG format)
        Merges new segments into corpus.jsonl
"""
import os
import re
import json
import hashlib
from pathlib import Path

GRAMMAR_ABBREVS_EN = [
    "vt.", "vi.", "v.aux.",
    "n.m.", "n.f.", "n.pl.", "n.coll.", "n.",
    "adj.", "adv.", "art.", "conj.", "prep.",
    "num.", "pron.", "intrj.", "intrg.",
    "expr.", "part.act.", "neg.", "dim.",
]

GRAMMAR_PATTERN = re.compile(
    r"\*(" + "|".join(re.escape(a) for a in GRAMMAR_ABBREVS_EN) + r")\*"
)

SKIP_WORDS = {
    "association", "sil", "formerly", "now", "written", "roman",
    "romanscript", "equivalents", "arabic", "list", "abbreviations",
    "script", "alternate", "active", "participle", "used", "lexicon",
}


def make_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:24]


def parse_english_lexicon(path: str) -> list[dict]:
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

        if line.startswith("$$") or line.startswith("|"):
            i += 1
            continue

        bold_match = re.match(r"\*\*([a-zA-Zʼʻ''éèêëàâôûîïüùç][\w'ʼʻ\-]*)\*\*", line)
        if not bold_match:
            i += 1
            continue

        phonetic = bold_match.group(1).strip()

        if phonetic.lower() in SKIP_WORDS or len(phonetic) < 2:
            i += 1
            continue

        block = line
        lookahead = 1
        while lookahead <= 6 and i + lookahead < len(lines):
            next_line = lines[i + lookahead].strip()
            if not next_line:
                lookahead += 1
                continue
            if next_line.startswith("**") and re.match(r"\*\*[a-zA-Z]", next_line):
                break
            if next_line.startswith("$$"):
                lookahead += 1
                continue
            block += " " + next_line
            lookahead += 1

        gram_match = GRAMMAR_PATTERN.search(block)
        if not gram_match:
            i += 1
            continue

        grammar = gram_match.group(1)
        after_grammar = block[gram_match.end():].strip()

        after_grammar = re.sub(r"\$\$.*?\$\$", "", after_grammar)
        after_grammar = re.sub(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+", "", after_grammar)
        after_grammar = re.sub(r"[ً-ٕ]", "", after_grammar)
        after_grammar = re.sub(r"\*impf?:?\*.*", "", after_grammar)
        after_grammar = re.sub(r"\*pf:?\*.*", "", after_grammar)
        after_grammar = re.sub(r"\*impr:?\*.*", "", after_grammar)
        after_grammar = re.sub(r"\*a\.\*.*", "", after_grammar)
        after_grammar = re.sub(r"\s+", " ", after_grammar).strip()
        after_grammar = after_grammar.strip(".,;: *")

        english = after_grammar.split(".")[0].strip() if "." in after_grammar else after_grammar
        english = english.strip(".,;: ")

        if not english or len(english) < 2 or len(english) > 200:
            i += 1
            continue

        if any(c in english for c in "$${}\\"):
            i += 1
            continue

        key = f"{phonetic.lower()}|{english.lower()}"
        if key not in seen:
            seen.add(key)
            entries.append({
                "id": make_id(key),
                "phonetic": phonetic,
                "english": english,
                "grammar": grammar,
                "source": "lexique_en_2016",
            })

        i += 1

    return entries


def export_rag_segments(entries: list[dict], output_path: str) -> int:
    segments = []
    seen_ids = set()

    gram_map = {
        "vt.": "transitive verb",
        "vi.": "intransitive verb",
        "n.m.": "masculine noun",
        "n.f.": "feminine noun",
        "n.pl.": "plural noun",
        "n.coll.": "collective noun",
        "n.": "noun",
        "adj.": "adjective",
        "adv.": "adverb",
        "conj.": "conjunction",
        "prep.": "preposition",
        "num.": "number",
        "pron.": "pronoun",
        "intrj.": "interjection",
        "expr.": "expression",
    }

    for entry in entries:
        phonetic = entry["phonetic"]
        english = entry["english"]
        grammar = entry.get("grammar", "")
        gram_label = gram_map.get(grammar, grammar)

        text = f"{phonetic} = {english} (en anglais)"
        if gram_label:
            text += f" ({gram_label})"
        text += f". Prononciation en arabe tchadien : {phonetic}."

        seg_id = make_id(f"vocab_en_{phonetic}_{english}")
        if seg_id not in seen_ids:
            seen_ids.add(seg_id)
            segments.append({
                "id": seg_id,
                "text": text,
                "source": "vocabulaire_lexique_en_2016",
            })

    with open(output_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(json.dumps(seg, ensure_ascii=False) + "\n")

    return len(segments)


def merge_into_corpus(segments_path: str, corpus_path: str) -> tuple[int, int]:
    existing_ids = set()
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            existing_ids.add(entry["id"])

    new_count = 0
    with open(segments_path, encoding="utf-8") as src:
        with open(corpus_path, "a", encoding="utf-8") as dst:
            for line in src:
                entry = json.loads(line)
                if entry["id"] not in existing_ids:
                    dst.write(line)
                    new_count += 1

    total = len(existing_ids) + new_count
    return new_count, total


if __name__ == "__main__":
    base = Path(os.environ.get("KALAM_BASE", "."))
    training = base / "data" / "training"

    print("=== Parsing English Lexicon 2016 ===")
    input_file = training / "SHU_Lexique_arabe_anglais_10e_2016_full.md"
    entries = parse_english_lexicon(str(input_file))
    print(f"  -> {len(entries)} entries extracted")

    output = base / "data" / "vocabulaire_en.jsonl"
    with open(output, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"  -> Saved to {output}")

    grammars = {}
    for e in entries:
        if e["grammar"]:
            grammars[e["grammar"]] = grammars.get(e["grammar"], 0) + 1

    print("\nBy grammar category:")
    for g, c in sorted(grammars.items(), key=lambda x: -x[1])[:10]:
        print(f"  {g} {c}")

    print("\nSample (first 10):")
    for e in entries[:10]:
        print(f"  {e['phonetic']:20s} | {e['grammar']:6s} | {e['english']}")

    print(f"\nSample (last 10):")
    for e in entries[-10:]:
        print(f"  {e['phonetic']:20s} | {e['grammar']:6s} | {e['english']}")

    print("\n=== Export RAG segments ===")
    segments_path = str(base / "data" / "vocab_en_segments.jsonl")
    n_segs = export_rag_segments(entries, segments_path)
    print(f"  -> {n_segs} RAG segments generated")

    print("\n=== Merge into corpus.jsonl ===")
    new, total = merge_into_corpus(segments_path, str(base / "corpus.jsonl"))
    print(f"  -> {new} new segments added")
    print(f"  -> corpus.jsonl total: {total} segments")
