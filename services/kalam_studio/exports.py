"""Exports SRT et JSONL, et format de piste attendu par Media Studio."""
import json

FIELDS = ("phonetic", "french", "arabic", "explanation")


def timestamp(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, rest = divmod(millis, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def caption_rows(segments, field="phonetic", offset=0.0, only_validated=False):
    if field not in FIELDS:
        raise ValueError("Champ inconnu : " + field)
    rows = []
    for seg in segments:
        if only_validated and seg["status"] != "valide":
            continue
        text = (seg.get(field) or "").strip()
        if text:
            rows.append({"start": round(seg["start"] + offset, 3), "end": round(seg["end"] + offset, 3),
                         "text": text})
    return rows


def to_srt(rows) -> str:
    blocks = [f"{i}\n{timestamp(r['start'])} --> {timestamp(r['end'])}\n{r['text']}"
              for i, r in enumerate(rows, 1)]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_jsonl(segments, media_titles=None) -> str:
    media_titles = media_titles or {}
    keys = ("id", "media_id", "start", "end", "arabic", "phonetic", "french", "explanation",
            "auto_phonetic", "auto_french", "auto_explanation", "status", "updated")
    lines = []
    for seg in segments:
        row = {k: seg.get(k) for k in keys}
        row["media_title"] = seg.get("media_title") or media_titles.get(seg["media_id"], "")
        row["language"] = "shu"
        lines.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")
