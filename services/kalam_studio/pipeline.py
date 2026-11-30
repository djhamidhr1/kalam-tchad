"""Reconnaissance (faster-whisper) puis enrichissement (Claude via Bedrock).

1. Whisper produit des segments horodatés en écriture arabe.
2. Claude propose pour chaque segment la phonétique latine SIL, la traduction
   française et une courte explication, aidé par le lexique Bible SHU.
"""
import json
import logging
import os
from threading import Lock
from typing import Callable

logger = logging.getLogger(__name__)
MODEL_ID = os.getenv("KALAM_LLM_MODEL", "us.anthropic.claude-sonnet-4-6")
BATCH = 12

SYSTEM = (
    "Tu es linguiste spécialiste de l'arabe tchadien (shuwa) de N'Djaména. "
    "On te donne des segments reconnus automatiquement par Whisper en écriture arabe ; "
    "la reconnaissance peut contenir des erreurs ou des formes d'arabe standard. "
    "Pour chaque segment, fournis :\n"
    "- phonetic : ce qui est dit, en arabe tchadien, écrit en alphabet latin selon l'orthographe "
    "du lexique SIL arabe tchadien–français : voyelles longues doublées (aa, ii, uu, ee, oo), "
    "consonnes géminées doublées, ch = ش, kh = خ, gh = غ, j = ج, y = ي, w = و ; "
    "minuscules sauf noms propres. Exemples : salaam aleekum, chukran, inta kikkeef, ana maachi fi l-suug.\n"
    "- french : traduction française naturelle et fidèle.\n"
    "- explanation : une ou deux phrases en français (mot clé, tournure tchadienne, ou doute "
    "sur la reconnaissance).\n"
    "Les « indices » donnent la graphie latine de certains mots dans la Bible SHU : utilise-les "
    "quand ils conviennent. Si un segment est inaudible ou n'est pas de l'arabe, laisse phonetic "
    "vide et dis-le dans explanation. Ne fusionne pas et ne réordonne pas les segments.\n"
    'Réponds uniquement en JSON : {"segments":[{"i":0,"phonetic":"...","french":"...","explanation":"..."}]}'
)


class WhisperTranscriber:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("KALAM_WHISPER_MODEL", "small")
        self.model = None
        self._lock = Lock()

    def _load(self):
        if self.model is None:
            from faster_whisper import WhisperModel
            threads = int(os.getenv("KALAM_WHISPER_THREADS", "3"))
            self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8",
                                      cpu_threads=threads)
        return self.model

    def transcribe(self, path, progress: Callable[[float], None] = lambda _: None) -> list[dict]:
        with self._lock:
            model = self._load()
            segments, info = model.transcribe(
                str(path), language="ar", beam_size=int(os.getenv("KALAM_WHISPER_BEAM", "2")),
                vad_filter=True, condition_on_previous_text=False)
            total = info.duration or 1
            result = []
            for seg in segments:
                text = seg.text.strip()
                if text:
                    result.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "arabic": text})
                progress(min(seg.end / total, 1.0))
        return result


def parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError("Réponse sans JSON")
    return json.loads(text[start:end])


class BedrockEnricher:
    def __init__(self, lexicon=None):
        self.lexicon = lexicon
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config
            self._client = boto3.client("bedrock-runtime", region_name="us-east-1", config=Config(
                connect_timeout=10, read_timeout=120, retries={"max_attempts": 2, "mode": "adaptive"}))
        return self._client

    def _payload(self, batch: list[dict]) -> str:
        items = []
        for i, seg in enumerate(batch):
            item = {"i": i, "arabe": seg["arabic"]}
            if self.lexicon is not None:
                hints = self.lexicon.hints(seg["arabic"])
                if hints:
                    item["indices"] = hints
            items.append(item)
        return json.dumps({"segments": items}, ensure_ascii=False)

    def enrich_batch(self, batch: list[dict]) -> list[dict]:
        body = json.dumps({"anthropic_version": "bedrock-2023-05-31", "max_tokens": 4000,
                           "system": SYSTEM,
                           "messages": [{"role": "user", "content": self._payload(batch)}]})
        response = self.client.invoke_model(modelId=MODEL_ID, contentType="application/json",
                                            accept="application/json", body=body)
        try:
            data = json.loads(response["body"].read())
        finally:
            response["body"].close()
        text = "".join(b["text"] for b in data["content"] if b.get("type") == "text")
        rows = {int(r["i"]): r for r in parse_json(text).get("segments", []) if "i" in r}
        return [{"phonetic": str(rows.get(i, {}).get("phonetic", "")).strip(),
                 "french": str(rows.get(i, {}).get("french", "")).strip(),
                 "explanation": str(rows.get(i, {}).get("explanation", "")).strip()}
                for i in range(len(batch))]
