"""Clean corpus.jsonl: remove junk entries, keep backup."""
import os
import json
import shutil
from pathlib import Path

corpus_path = Path(os.environ.get('KALAM_BASE', '.')) / 'corpus.jsonl'
backup_path = corpus_path.with_suffix('.jsonl.bak')

# Backup
shutil.copy2(corpus_path, backup_path)
print(f"Backup: {backup_path}")

with open(corpus_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

HEADER_JUNK = {'Chadian Arabic __', 'English', 'Lexicon', 'Shuwa Arabic',
               'Chadian Arabic', 'Table of Contents'}
MIN_TEXT_LEN = 5

kept = []
removed_short = 0
removed_junk = 0
removed_conv_unvalidated = 0

for line in lines:
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    text = row['text'].strip()

    # Remove unvalidated conversation entries (AI responses injected as corpus)
    if row.get('source', '').startswith('conversation') and not row.get('validated'):
        removed_conv_unvalidated += 1
        continue

    # Remove header junk
    if text in HEADER_JUNK:
        removed_junk += 1
        continue

    # Remove very short fragments (OCR noise)
    if len(text) < MIN_TEXT_LEN:
        removed_short += 1
        continue

    # Remove pure page numbers
    if text.isdigit():
        removed_junk += 1
        continue

    kept.append(line)

with open(corpus_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(kept) + '\n')

print(f"Original: {len(lines)}")
print(f"Kept: {len(kept)}")
print(f"Removed short (<{MIN_TEXT_LEN} chars): {removed_short}")
print(f"Removed junk/headers: {removed_junk}")
print(f"Removed unvalidated conversations: {removed_conv_unvalidated}")
print(f"Total removed: {len(lines) - len(kept)}")
print("\nCorpus needs FAISS rebuild: python rag_search.py --build")
