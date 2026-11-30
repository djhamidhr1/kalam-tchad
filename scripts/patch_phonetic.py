"""Patch arabic_api.py and conversation_store.py to add answer_phonetic field."""
import os
import sys

def patch_api(path: str) -> None:
    code = open(path, encoding="utf-8").read()
    changes = 0

    # 1. SYSTEM prompt: add answer_phonetic line
    old_line = '    "answer_arabic = ta r\\u00e9ponse en arabe tchadien (pas une explication). "\n    "answer_french'
    if old_line in code:
        code = code.replace(
            '    "answer_arabic = ta r\\u00e9ponse en arabe tchadien (pas une explication). "\n    "answer_french',
            '    "answer_arabic = ta r\\u00e9ponse en arabe tchadien (pas une explication). "\n'
            '    "answer_phonetic = prononciation phon\\u00e9tique en lettres latines de ta r\\u00e9ponse arabe (ex: salamaleikoum). "\n'
            '    "answer_french'
        )
        changes += 1
        print("OK: SYSTEM prompt - added answer_phonetic line")

    # Update JSON example in prompt
    old_json = '\'JSON brut: {"answer_arabic": "...", "answer_french": "..."}. \''
    new_json = '\'JSON brut: {"answer_arabic": "...", "answer_phonetic": "...", "answer_french": "..."}. \''
    if old_json in code:
        code = code.replace(old_json, new_json)
        changes += 1
        print("OK: SYSTEM prompt - updated JSON example")

    # 2. Answer model: add answer_phonetic field
    old_model = '    answer_arabic: str = Field(min_length=1)\n    answer_french: str = Field(min_length=1)'
    new_model = '    answer_arabic: str = Field(min_length=1)\n    answer_phonetic: str = Field(default="")\n    answer_french: str = Field(min_length=1)'
    if old_model in code:
        code = code.replace(old_model, new_model)
        changes += 1
        print("OK: Answer model - added answer_phonetic")

    # 3. save() call: add phonetic param
    old_save = 'app.state.store.save(payload.session_id, payload.question, answer.answer_arabic, answer.answer_french)'
    new_save = 'app.state.store.save(payload.session_id, payload.question, answer.answer_arabic, answer.answer_phonetic, answer.answer_french)'
    if old_save in code:
        code = code.replace(old_save, new_save)
        changes += 1
        print("OK: save() call - added phonetic param")

    open(path, "w", encoding="utf-8").write(code)
    print(f"arabic_api.py: {changes} changes applied")


def patch_store(path: str) -> None:
    code = open(path, encoding="utf-8").read()
    changes = 0

    # 1. CREATE TABLE: add phonetic column
    old_create = 'question TEXT NOT NULL, arabic TEXT NOT NULL, french TEXT NOT NULL, created TEXT NOT NULL'
    new_create = "question TEXT NOT NULL, arabic TEXT NOT NULL, phonetic TEXT NOT NULL DEFAULT '', french TEXT NOT NULL, created TEXT NOT NULL"
    if old_create in code:
        code = code.replace(old_create, new_create)
        changes += 1
        print("OK: CREATE TABLE - added phonetic column")

    # 2. save() signature
    old_sig = 'def save(self, session, question, arabic, french):'
    new_sig = 'def save(self, session, question, arabic, phonetic, french):'
    if old_sig in code:
        code = code.replace(old_sig, new_sig)
        changes += 1
        print("OK: save() signature - added phonetic")

    # 3. INSERT: add phonetic value
    old_insert = "db.execute('INSERT INTO exchanges VALUES (?, ?, ?, ?, ?, ?, 0)', (identifier, session, question, arabic, french,"
    new_insert = "db.execute('INSERT INTO exchanges VALUES (?, ?, ?, ?, ?, ?, ?, 0)', (identifier, session, question, arabic, phonetic, french,"
    if old_insert in code:
        code = code.replace(old_insert, new_insert)
        changes += 1
        print("OK: INSERT - added phonetic value")

    open(path, "w", encoding="utf-8").write(code)
    print(f"conversation_store.py: {changes} changes applied")


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KALAM_BASE", ".")
    patch_api(f"{base}/services/arabic_api.py")
    patch_store(f"{base}/services/conversation_store.py")
