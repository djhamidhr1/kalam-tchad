#!/usr/bin/env python3
"""Prepare a private Colab job; return its browser download to the LAN by SCP.

No Google key is required for the default notebook-upload/browser-download flow.
Optional GOOGLE_DRIVE_ACCESS_TOKEN uploads the input ZIP and notebook privately.
Colab allocation/authentication and Run all require the user's Colab UI.
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent



def default_downloads():
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                folder, _ = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")
                return Path(os.path.expandvars(folder))
        except OSError:
            pass
    return default_downloads()

def run(command):
    subprocess.run([str(part) for part in command], check=True)


def remote(server, command):
    run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", server, command])


def notebook(job, bundle_file_id=None):
    def cell(source, kind="code"):
        out = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
        if kind == "code":
            out.update(execution_count=None, outputs=[])
        return out
    intro = (
        "# Kalam Tchad IA - rebuild GPU\n"
        "Choisir Execution > Modifier le type d'execution > GPU T4, puis Tout executer.\n"
        "Le corpus reste prive. Autoriser Google uniquement si l'entree vient de Drive.\n"
        "Le notebook encode avec le MEME MiniLM 384 dimensions et normalise en float32.\n"
        "Le temps depend du GPU disponible, des telechargements et des textes. "
        "L'objectif <15 min doit etre mesure, il n'est pas garanti.\n"
        "Lancer en parallele sur le PC la commande watch indiquee dans le README du job : "
        "le retour vers le serveur LAN est automatise par SCP apres le telechargement navigateur.\n"
    )
    setup = (
        "import subprocess, sys, torch\n"
        "assert torch.cuda.is_available(), 'Selectionner un GPU dans le type de runtime Colab'\n"
        "print(torch.cuda.get_device_name(0))\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', "
        "'sentence-transformers>=5,<6', 'faiss-cpu>=1.8,<2'], check=True)\n"
    )
    fetch = (
        "from pathlib import Path\nimport json, zipfile, shutil, io\n"
        "work = Path('/content/kalam-job'); work.mkdir(exist_ok=True)\n"
        f"bundle_file_id = {bundle_file_id!r}\n"
        "bundle = work / 'colab-input.zip'\n"
        "if bundle_file_id:\n"
        "    from google.colab import auth\n"
        "    import google.auth\n"
        "    from googleapiclient.discovery import build\n"
        "    from googleapiclient.http import MediaIoBaseDownload\n"
        "    auth.authenticate_user()\n"
        "    credentials, _ = google.auth.default()\n"
        "    drive = build('drive', 'v3', credentials=credentials)\n"
        "    request = drive.files().get_media(fileId=bundle_file_id)\n"
        "    with bundle.open('wb') as stream:\n"
        "        download = MediaIoBaseDownload(stream, request, chunksize=8*1024*1024)\n"
        "        done = False\n"
        "        while not done:\n"
        "            status, done = download.next_chunk()\n"
        "            print(round(status.progress()*100), '%')\n"
        "else:\n"
        "    from google.colab import files\n"
        "    uploaded = files.upload()\n"
        "    assert len(uploaded)==1, 'Importer le ZIP colab-input du job'\n"
        "    bundle.write_bytes(next(iter(uploaded.values())))\n"
        "with zipfile.ZipFile(bundle) as archive:\n"
        "    allowed = {'corpus.jsonl','rebuild_index_fast.py','job.json'}\n"
        "    assert len(archive.namelist())==3 and set(archive.namelist())==allowed\n"
        "    for name in allowed:\n"
        "        with archive.open(name) as src, (work/name).open('wb') as dst:\n"
        "            shutil.copyfileobj(src,dst)\n"
        "job = json.loads((work/'job.json').read_text())\n"
        "import hashlib\n"
        "assert hashlib.sha256((work/'corpus.jsonl').read_bytes()).hexdigest()==job['corpus_sha256']\n"
        f"assert job['id'] == {job['id']!r}, 'Mauvais paquet / mauvais notebook'\n"
    )
    encode = (
        "import subprocess, sys, time\n"
        "result = Path('/content') / job['artifact_name']\n"
        "command=[sys.executable,str(work/'rebuild_index_fast.py'),'build',"
        "'--corpus',str(work/'corpus.jsonl'),'--device','cuda','--precision','fp16',"
        "'--batch-size','512','--output','/content/kalam-index-output',"
        "'--work-dir','/content/kalam-index-cache','--bundle',str(result)]\n"
        "if job.get('revision'): command += ['--revision',job['revision']]\n"
        "if job.get('scp_to'): command += ['--scp-to',job['scp_to']]\n"
        "subprocess.run(command,check=True)\n"
    )
    download = (
        "from google.colab import files\n"
        "print('Resultat:', result, 'octets:',result.stat().st_size)\n"
        "files.download(str(result))\n"
        "print('Le watcher du PC verifie le corpus puis transfere et installe via SCP.')\n"
    )
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "cells": [cell(intro, "markdown"), cell(setup), cell(fetch), cell(encode), cell(download)]}


def upload_drive(path, token):
    """Resumable Drive v3 upload, private by default; never log the bearer token."""
    path = Path(path)
    mime = "application/vnd.google.colaboratory" if path.suffix == ".ipynb" else "application/zip"
    body = json.dumps({"name": path.name, "mimeType": mime}).encode()
    request = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,webViewLink",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8",
                 "X-Upload-Content-Type": mime,
                 "X-Upload-Content-Length": str(path.stat().st_size)})
    with urllib.request.urlopen(request, timeout=60) as response:
        location = response.headers["Location"]
    request = urllib.request.Request(location, data=path.read_bytes(), method="PUT",
                                     headers={"Authorization": f"Bearer {token}",
                                              "Content-Type": mime})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def prepare(args):
    from rebuild_index_fast import load_corpus
    job_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = args.output.resolve() / job_id
    directory.mkdir(parents=True)
    corpus = directory / "corpus.jsonl"
    if args.corpus:
        shutil.copy2(args.corpus, corpus)
    else:
        run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
             f"{args.server}:{args.project}/corpus.jsonl", corpus])
    rows, signature = load_corpus(corpus)
    revision = args.revision
    if not revision:
        # Read only the nonsecret cached model commit. No account files are transferred.
        command = "cat ~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/refs/main"
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                 args.server, command], capture_output=True, text=True)
        candidate = result.stdout.strip()
        if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", candidate):
            revision = candidate
    job = {"id": job_id, "corpus_sha256": signature, "count": len(rows), "revision": revision,
           "server": args.server, "project": args.project,
           "artifact_name": f"kalam-index-{job_id}.zip", "scp_to": args.scp_to}
    (directory / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    shutil.copy2(ROOT / "rebuild_index_fast.py", directory / "rebuild_index_fast.py")
    bundle = directory / f"colab-input-{job_id}.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name in ("corpus.jsonl", "rebuild_index_fast.py", "job.json"):
            archive.write(directory / name, name)
    token = os.getenv(args.access_token_env, "")
    file_id = args.bundle_file_id
    if token:
        uploaded = upload_drive(bundle, token)
        file_id = uploaded["id"]
        print(json.dumps({"private_bundle": uploaded}))
    book = directory / "Kalam-rebuild-GPU.ipynb"
    book.write_text(json.dumps(notebook(job, file_id), ensure_ascii=False, indent=2), encoding="utf-8")
    if token:
        print(json.dumps({"private_notebook": upload_drive(book, token)}))
    watch_command = (f'python upload_corpus_colab.py watch --job "{directory / "job.json"}" '
                     f'--downloads "{default_downloads()}" --restart')
    (directory / "README.txt").write_text(
        "1. Ouvrir Kalam-rebuild-GPU.ipynb dans https://colab.research.google.com/\n"
        "2. Selectionner GPU T4, puis Tout executer. Si besoin, importer le ZIP colab-input.\n"
        "3. Sur le PC, lancer avant la fin du notebook :\n" + watch_command + "\n"
        "Adapter --downloads au dossier de telechargement du navigateur.\n"
        "Colab ne peut pas joindre le serveur local directement : le PC relaie par SCP.\n"
        "Le watcher refuse tout resultat d'un autre corpus. L'API est redemarree seule.\n",
        encoding="utf-8")
    print(json.dumps({"job": str(directory / "job.json"), "input_bundle": str(bundle),
                      "notebook": str(book), "count": len(rows), "revision": revision,
                      "watch_command": watch_command}, indent=2))


def watch(args):
    job = json.loads(args.job.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9TZ-]+-[0-9a-f]{8}", job["id"]):
        raise ValueError("Invalid job id")
    expected = args.downloads.resolve() / job["artifact_name"]
    deadline = time.monotonic() + args.timeout
    print(f"Waiting for {expected}", flush=True)
    while time.monotonic() < deadline:
        if expected.is_file() and zipfile.is_zipfile(expected):
            try:
                with zipfile.ZipFile(expected) as archive:
                    manifest = json.loads(archive.read("build_manifest.json"))
                if manifest.get("corpus_sha256") != job["corpus_sha256"] or manifest.get("count") != job["count"]:
                    raise ValueError("Downloaded artifact belongs to a different corpus")
                break
            except (zipfile.BadZipFile, OSError):
                pass
        time.sleep(3)
    else:
        raise TimeoutError("No complete Colab result downloaded before timeout")
    incoming = job["project"].rstrip("/") + "/.index-fast/incoming"
    remote(job["server"], "mkdir -p -- " + shlex.quote(incoming))
    destination = incoming + "/" + job["artifact_name"]
    run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", expected,
         f"{job['server']}:{destination}"])
    command = [job["project"] + "/venv/bin/python", job["project"] + "/rebuild_index_fast.py",
               "install", "--artifact", destination, "--project", job["project"]]
    if args.validate_only:
        command.append("--validate-only")
    elif args.restart:
        command.append("--restart")
    if args.replace_legacy and not args.validate_only:
        command.append("--replace-legacy")
    remote(job["server"], shlex.join(command))
    print("SCP return and server validation completed.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("prepare")
    cmd.add_argument("--server", default=os.environ.get("KALAM_SERVER", "user@server"))
    cmd.add_argument("--project", default=os.environ.get("KALAM_REMOTE_PROJECT", "~/kalam-tchad"))
    cmd.add_argument("--corpus", type=Path, help="Use a local corpus instead of downloading by SCP")
    cmd.add_argument("--output", type=Path, default=ROOT / ".colab-jobs")
    cmd.add_argument("--revision")
    cmd.add_argument("--bundle-file-id", help="Private Drive ID of an already-uploaded input bundle")
    cmd.add_argument("--access-token-env", default="GOOGLE_DRIVE_ACCESS_TOKEN")
    cmd.add_argument("--scp-to", help="Optional direct return from Colab to an already reachable SSH endpoint")
    cmd.set_defaults(run=prepare)
    cmd = commands.add_parser("watch")
    cmd.add_argument("--job", type=Path, required=True)
    cmd.add_argument("--downloads", type=Path, default=default_downloads())
    cmd.add_argument("--timeout", type=int, default=7200)
    cmd.add_argument("--restart", action="store_true")
    cmd.add_argument("--validate-only", action="store_true")
    cmd.add_argument("--replace-legacy", action="store_true", help="Stop a redundant legacy CPU rebuild only after validating the new result")
    cmd.set_defaults(run=watch)
    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
