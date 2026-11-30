"""Lexique arabe → phonétique SIL tiré des versets bilingues de la Bible SHU.

Quand un verset a le même nombre de mots en écriture arabe et latine, les mots
sont appariés par position. On garde la graphie latine la plus fréquente.
Le résultat sert d'indices au modèle de langue, pas de vérité absolue.
"""
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)
HARAKAT = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
ARABIC_PUNCT = re.compile(r"[^ء-ي\s]")
LATIN_PUNCT = re.compile(r"[^\wʼ'‑-]", re.UNICODE)


def normalize_arabic(word: str) -> str:
    word = HARAKAT.sub("", word)
    word = re.sub("[أإآٱ]", "ا", word).replace("ى", "ي").replace("ة", "ه")
    return ARABIC_PUNCT.sub("", word).strip()


def normalize_latin(word: str) -> str:
    return LATIN_PUNCT.sub("", word.replace("‑", "-")).strip("-").lower()


def build(source: Path) -> dict[str, str]:
    counts: dict[str, Counter] = defaultdict(Counter)
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("type") != "bible" or not row.get("arabic"):
                continue
            arabic = [normalize_arabic(w) for w in row["arabic"].split()]
            latin = [normalize_latin(w) for w in row["phonetic"].split()]
            arabic = [w for w in arabic if w]
            latin = [w for w in latin if w]
            if len(arabic) != len(latin):
                continue
            for a, l in zip(arabic, latin):
                counts[a][l] += 1
    return {a: c.most_common(1)[0][0] for a, c in counts.items()}


class Lexicon:
    def __init__(self, source: Path, cache: Path):
        self.source, self.cache = source, cache
        self._map: dict[str, str] | None = None

    @property
    def words(self) -> dict[str, str]:
        if self._map is None:
            self._map = self._load()
        return self._map

    def _load(self) -> dict[str, str]:
        try:
            if self.cache.exists() and self.cache.stat().st_mtime >= self.source.stat().st_mtime:
                return json.loads(self.cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Cache lexique illisible, reconstruction")
        if not self.source.exists():
            logger.warning("Source lexique absente : %s", self.source)
            return {}
        mapping = build(self.source)
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
        logger.info("Lexique arabe→latin : %d mots", len(mapping))
        return mapping

    def hints(self, text: str, limit: int = 25) -> dict[str, str]:
        found = {}
        for word in text.split():
            key = normalize_arabic(word)
            if key and key in self.words and key not in found:
                found[key] = self.words[key]
            if len(found) >= limit:
                break
        return found
