"""Conversion audio (ffmpeg), mesure de durée et téléchargement de liens (yt-dlp)."""
import ipaddress
import json
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlparse

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp"}
MAX_DOWNLOAD = 700 * 1024 * 1024


def probe(path: Path) -> tuple[float, bool]:
    """Retourne (durée en secondes, contient une vidéo)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=60, check=False)
    if out.returncode:
        raise ValueError("Fichier média illisible : " + out.stderr.strip()[:200])
    data = json.loads(out.stdout or "{}")
    types = {s.get("codec_type") for s in data.get("streams", [])}
    if "audio" not in types:
        raise ValueError("Ce fichier ne contient pas de piste audio.")
    return float(data.get("format", {}).get("duration") or 0), "video" in types


def extract_audio(src: Path, dst: Path, start: float = 0, end: float | None = None) -> None:
    """Crée une copie AAC mono lisible partout (iOS compris) ; l'original reste intact."""
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    # -ss et -to placés avant -i sont des positions absolues dans la source.
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", "22050", "-c:a", "aac", "-b:a", "64k", str(dst)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
    if out.returncode or not dst.exists() or dst.stat().st_size == 0:
        raise ValueError("Conversion audio impossible : " + out.stderr.strip()[:300])


def check_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Lien invalide : utilisez une adresse http(s).")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        raise ValueError("Nom de domaine introuvable.") from None
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if address.is_private or address.is_loopback or address.is_link_local or address.is_reserved:
            raise ValueError("Les adresses locales ou privées sont refusées.")


def download(url: str, folder: Path) -> tuple[Path, str]:
    """Télécharge le meilleur audio (ou la vidéo) d'un lien pris en charge par yt-dlp."""
    check_public_url(url)
    try:
        import yt_dlp
    except ImportError:
        raise ValueError("yt-dlp n'est pas installé sur le serveur.") from None
    options = {
        "format": "bestaudio/best", "outtmpl": str(folder / "original.%(ext)s"),
        "noplaylist": True, "quiet": True, "no_warnings": True,
        "max_filesize": MAX_DOWNLOAD, "restrictfilenames": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:  # yt-dlp lève des types variés
        raise ValueError("Téléchargement impossible : " + str(exc)[:300]) from None
    files = sorted(folder.glob("original.*"))
    if not files:
        raise ValueError("Aucun fichier téléchargé (lien non pris en charge ou trop volumineux).")
    return files[0], (info or {}).get("title") or url
