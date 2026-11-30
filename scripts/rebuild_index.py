"""Rebuild FAISS index from corpus.jsonl."""
import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

print("Loading model...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

print("Loading corpus...")
texts = []
ids = []
with open("corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line)
        texts.append(entry["text"])
        ids.append(entry["id"])

print(f"Encoding {len(texts)} segments...")
embeddings = model.encode(texts, show_progress_bar=True, batch_size=256)

print("Building FAISS index...")
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
faiss.normalize_L2(embeddings)
index.add(embeddings)

print("Saving...")
faiss.write_index(index, "index/vectors.faiss")
with open("index/ids.json", "w") as f:
    json.dump(ids, f)

size_mo = os.path.getsize("index/vectors.faiss") / 1024 / 1024
print(f"Done: {index.ntotal} vectors, dim={dim}, index={size_mo:.1f} Mo")
