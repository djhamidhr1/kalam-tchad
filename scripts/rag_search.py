"""Recherche sémantique multilingue FAISS / بحث دلالي متعدد اللغات."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class RAGSearch:
    def __init__(self, corpus=ROOT / "corpus.jsonl", index_dir=ROOT / "index", model_name=DEFAULT_MODEL):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.faiss = faiss
        self.corpus = Path(corpus)
        self.index_dir = Path(index_dir)
        content = self.corpus.read_bytes()
        self.rows = []
        ids = set()
        for line_number, line in enumerate(content.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            valid_id = isinstance(row, dict) and not isinstance(row.get("id"), bool) and isinstance(row.get("id"), (str, int)) and bool(str(row["id"]).strip())
            if not valid_id or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("text", "source")):
                raise ValueError(f"Segment invalide / مقطع غير صالح : ligne {line_number}")
            if str(row["id"]) in ids:
                raise ValueError(f"ID dupliqué / معرّف مكرر : {row['id']}")
            ids.add(str(row["id"]))
            self.rows.append(row)
        if not self.rows:
            raise ValueError("Corpus vide / مجموعة النصوص فارغة")
        self.signature = {"corpus_sha256": hashlib.sha256(content).hexdigest(), "model": model_name, "format": 1}
        self.model = SentenceTransformer(model_name)
        self.index = None

    def build(self):
        # Vecteurs normalisés : produit scalaire = cosinus / تطبيع المتجهات لحساب التشابه
        vectors = self.model.encode([r["text"] for r in self.rows], batch_size=32,
                                    normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=True).astype("float32")
        self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(self.index_dir / "vectors.faiss"))
        (self.index_dir / "metadata.json").write_text(json.dumps(self.signature), encoding="utf-8")

    def load_or_build(self):
        # Reconstruire si le corpus ou le modèle change / إعادة البناء عند تغيير النصوص أو النموذج
        try:
            metadata = json.loads((self.index_dir / "metadata.json").read_text(encoding="utf-8"))
            if metadata == self.signature:
                index = self.faiss.read_index(str(self.index_dir / "vectors.faiss"))
                if index.ntotal == len(self.rows) and index.d == self.model.get_sentence_embedding_dimension():
                    self.index = index
                    return
        except (OSError, ValueError, RuntimeError):
            pass
        self.build()

    def search(self, question, top_k=5):
        if not question.strip() or top_k < 1:
            raise ValueError("Question vide ou top_k invalide / سؤال فارغ أو عدد غير صالح")
        if self.index is None:
            self.load_or_build()
        vector = self.model.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, positions = self.index.search(vector, min(top_k, len(self.rows)))
        return [{**self.rows[int(position)], "score": float(score)}
                for score, position in zip(scores[0], positions[0]) if position >= 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--corpus", type=Path, default=ROOT / "corpus.jsonl")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "index")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if not args.build and not args.question:
        parser.error("Indiquez une question ou --build / أدخل سؤالاً أو --build")
    try:
        rag = RAGSearch(args.corpus, args.index_dir, args.embedding_model)
        if args.build:
            rag.build()
            print("Index créé / تم إنشاء الفهرس")
        if args.question:
            print(json.dumps(rag.search(args.question, args.top_k), ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Erreur / خطأ : {exc}\n")


if __name__ == "__main__":
    main()
