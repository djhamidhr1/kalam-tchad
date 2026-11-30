#!/usr/bin/env python3
"""Rebuild a MiniLM/384 FAISS index on CUDA; validate and install Colab results.

Python 3.11+. No model/provider change. Build is staged; production changes only
with the install subcommand. CPU builds require --device cpu explicitly.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384
FILES = ("vectors.faiss", "ids.json", "metadata.json", "build_manifest.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_corpus(path):
    path = Path(path)
    digest = hashlib.sha256()
    rows, seen = [], set()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Invalid corpus object at line {number}")
            ident = row.get("id")
            if isinstance(ident, bool) or not isinstance(ident, (str, int)) or not str(ident).strip():
                raise ValueError(f"Invalid id at line {number}")
            if str(ident) in seen:
                raise ValueError(f"Duplicate/colliding id at line {number}: {ident!r}")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("text", "source")):
                raise ValueError(f"Invalid text/source at line {number}")
            seen.add(str(ident))
            rows.append(row)
    if not rows:
        raise ValueError("Empty corpus")
    return rows, digest.hexdigest()


@contextlib.contextmanager
def exclusive_lock(path):
    # Linux server and Colab. Kernel locks release automatically after a crash.
    import fcntl
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another rebuild/install holds {path}") from exc
        yield


def validate_vectors(vectors):
    import numpy as np
    if vectors.ndim != 2 or vectors.shape[1] != DIM:
        raise ValueError(f"Unexpected embedding shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embeddings")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-4):
        raise ValueError("Embeddings must be nonzero and L2-normalized")


def encode_block(model, texts, batch_size, device):
    import numpy as np
    import torch
    while True:
        try:
            with torch.inference_mode():
                vectors = model.encode(
                    texts, batch_size=batch_size, device=device,
                    convert_to_numpy=True, normalize_embeddings=False,
                    show_progress_bar=False,
                )
            vectors = np.ascontiguousarray(vectors, dtype="float32")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(vectors).all() or np.any(norms == 0):
                raise ValueError("Model returned invalid embeddings")
            vectors /= norms
            validate_vectors(vectors)
            return vectors, batch_size
        except RuntimeError as exc:
            if device != "cuda" or "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            print(f"CUDA OOM: retry with batch_size={batch_size}", flush=True)


def build(args):
    started = time.perf_counter()
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    corpus = args.corpus.resolve()
    output = args.output.resolve()
    if output == (ROOT / "index").resolve():
        raise ValueError("Build into a staging directory, then use install")
    rows, signature = load_corpus(corpus)
    full_count = len(rows)
    if args.limit:
        rows = rows[:args.limit]
    device = args.device
    if device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU. Use upload_corpus_colab.py, or explicitly --device cpu for a benchmark.")
        device = "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: select a GPU runtime in Colab")
    if device == "cpu" and args.precision == "fp16":
        raise ValueError("CPU fp16 is not supported here; use --precision auto or fp32")
    if args.precision == "auto":
        args.precision = "fp16" if device == "cuda" else "fp32"
    if args.scp_to and not args.bundle:
        raise ValueError("--scp-to requires --bundle")
    if not args.revision:
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(MODEL, allow_patterns=["config.json"])
        args.revision = Path(snapshot).name
    torch.set_num_threads(args.threads)
    unique, positions, lookup = [], [], {}
    for row in rows:
        text = row["text"]
        if text not in lookup:
            lookup[text] = len(unique)
            unique.append(text)
        positions.append(lookup[text])
    # Global length bucketing reduces padding without changing FAISS/ID order.
    order = sorted(range(len(unique)), key=lambda i: len(unique[i]), reverse=True)
    identity = {
        "corpus_sha256": signature, "model": MODEL, "revision": args.revision,
        "precision": args.precision, "device": device, "rows": len(rows),
        "chunk_size": args.chunk_size, "format": 1,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    work = args.work_dir.resolve() / key
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in FILES):
        raise ValueError(f"Output already populated: {output}")
    with exclusive_lock(work / ".lock"):
        matrix = np.memmap(work / "vectors.f32", mode="w+", dtype="float32", shape=(len(unique), DIM))
        model = None
        batch_size = args.batch_size
        encoded = 0
        encode_seconds = 0.0
        for begin in range(0, len(order), args.chunk_size):
            indices = order[begin:begin + args.chunk_size]
            cached = work / f"block-{begin:09}.npy"
            if cached.is_file():
                vectors = np.load(cached, allow_pickle=False)
                validate_vectors(vectors)
                if len(vectors) != len(indices):
                    raise ValueError(f"Invalid cache length: {cached}")
            else:
                if model is None:
                    kwargs = {"device": device}
                    if args.revision:
                        kwargs["revision"] = args.revision
                    model = SentenceTransformer(MODEL, **kwargs)
                    if model.get_sentence_embedding_dimension() != DIM:
                        raise ValueError("Model dimension changed")
                    if device == "cuda" and args.precision in ("auto", "fp16"):
                        model.half()
                    model.eval()
                    print(json.dumps({"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                                      "model": MODEL, "max_seq_length": model.max_seq_length}), flush=True)
                tick = time.perf_counter()
                vectors, batch_size = encode_block(model, [unique[i] for i in indices], batch_size, device)
                encode_seconds += time.perf_counter() - tick
                encoded += len(indices)
                temporary = cached.with_suffix(".part")
                with temporary.open("wb") as stream:
                    np.save(stream, vectors, allow_pickle=False)
                os.replace(temporary, cached)
            matrix[indices] = vectors
            matrix.flush()
            rate = encoded / encode_seconds if encode_seconds else None
            print(json.dumps({"unique_done": begin + len(indices), "unique_total": len(unique),
                              "rows_total": len(rows), "batch_size": batch_size,
                              "encoding_rows_per_second": round(rate, 1) if rate else None}), flush=True)
        # Re-expand exact duplicate texts in original corpus order.
        index = faiss.IndexFlatIP(DIM)
        for begin in range(0, len(rows), args.chunk_size):
            vectors = np.ascontiguousarray(matrix[positions[begin:begin + args.chunk_size]], dtype="float32")
            validate_vectors(vectors)
            index.add(vectors)
        if sha256(corpus) != signature:
            raise RuntimeError("Corpus changed during encoding; refusing publication")
        faiss.write_index(index, str(output / "vectors.faiss"))
        atomic_json(output / "ids.json", [row["id"] for row in rows])
        # EXACT schema required by rag_search.RAGSearch.load_or_build().
        atomic_json(output / "metadata.json", {"corpus_sha256": signature, "model": MODEL, "format": 1})
        manifest = {
            "format": 1, "corpus_sha256": signature, "model": MODEL, "revision": args.revision,
            "dimension": DIM, "count": len(rows), "full_count": full_count,
            "unique_texts": len(unique), "normalized": True, "metric": "inner_product",
            "device": device, "precision": args.precision, "elapsed_seconds": round(time.perf_counter() - started, 3),
            "encoding_seconds": round(encode_seconds, 3),
            "encoded_uncached": encoded,
            "artifacts": {name: sha256(output / name) for name in FILES[:-1]},
        }
        atomic_json(output / "build_manifest.json", manifest)
        del matrix
    if args.bundle:
        args.bundle.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.bundle.with_name(args.bundle.name + ".part")
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name in FILES:
                archive.write(output / name, name)
        os.replace(temporary, args.bundle)
    if args.scp_to:
        if not args.bundle:
            raise ValueError("--scp-to requires --bundle")
        subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                        str(args.bundle), args.scp_to], check=True)
    print(json.dumps(manifest, indent=2), flush=True)
    if args.limit and encode_seconds:
        print(f"Benchmark only: projected uncached encoding of {full_count} rows: "
              f"{full_count * encode_seconds / encoded / 60:.1f} min (excludes downloads/transfers).")


def inspect_artifact(directory, corpus):
    import faiss
    import numpy as np
    directory = Path(directory)
    rows, signature = load_corpus(corpus)
    manifest = json.loads((directory / "build_manifest.json").read_text(encoding="utf-8"))
    expected = {"corpus_sha256": signature, "model": MODEL, "format": 1}
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata != expected or manifest.get("model") != MODEL or manifest.get("corpus_sha256") != signature:
        raise ValueError("Corpus/model/metadata mismatch")
    if manifest.get("full_count") != len(rows) or manifest.get("count") != len(rows):
        raise ValueError("Partial/benchmark index cannot be installed")
    if manifest.get("dimension") != DIM or manifest.get("normalized") is not True or manifest.get("metric") != "inner_product":
        raise ValueError("Incompatible embedding contract")
    if set(manifest.get("artifacts", {})) != set(FILES[:-1]):
        raise ValueError("Incomplete artifact manifest")
    for name, digest in manifest["artifacts"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Corrupt artifact: {name}")
    ids = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
    # JSON serialization distinguishes numeric IDs from string IDs.
    if json.dumps(ids, ensure_ascii=False) != json.dumps([row["id"] for row in rows], ensure_ascii=False):
        raise ValueError("IDs do not match corpus order/types")
    index = faiss.read_index(str(directory / "vectors.faiss"))
    if not isinstance(index, faiss.IndexFlatIP) or index.d != DIM or index.ntotal != len(rows):
        raise ValueError("Invalid FAISS type, dimension or count")
    for begin in range(0, index.ntotal, 8192):
        validate_vectors(index.reconstruct_n(begin, min(8192, index.ntotal - begin)))
    return manifest


def unpack_artifact(artifact, target, max_bytes):
    with zipfile.ZipFile(artifact) as archive:
        names = archive.namelist()
        if len(names) != len(FILES) or set(names) != set(FILES):
            raise ValueError("Unexpected archive members")
        if sum(info.file_size for info in archive.infolist()) > max_bytes:
            raise ValueError("Archive is too large for this corpus")
        for name in FILES:
            with archive.open(name) as source, (Path(target) / name).open("wb") as destination:
                shutil.copyfileobj(source, destination)


def old_build_running(root):
    proc = Path("/proc")
    if not proc.exists():
        return False
    for item in proc.iterdir():
        if not item.name.isdigit() or int(item.name) == os.getpid():
            continue
        try:
            if (item / "cwd").resolve() != root.resolve():
                continue
            argv = (item / "cmdline").read_bytes().decode().split("\0")
            if any(Path(arg).name == "rebuild_index.py" for arg in argv if arg):
                return True
        except (OSError, UnicodeError):
            continue
    return False



def stop_legacy_build(root):
    """Stop only our same-project legacy encoder, after validating its replacement."""
    import signal
    pids = []
    for item in Path("/proc").iterdir():
        if not item.name.isdigit() or int(item.name) == os.getpid():
            continue
        try:
            if (item / "cwd").resolve() != root.resolve():
                continue
            argv = (item / "cmdline").read_bytes().decode().split("\0")
            if any(Path(arg).name == "rebuild_index.py" for arg in argv if arg):
                if item.stat().st_uid != os.getuid():
                    raise RuntimeError("Legacy rebuild is owned by another user")
                pids.append(int(item.name))
        except (OSError, UnicodeError):
            continue
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 30
    while pids and time.monotonic() < deadline:
        pids = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        if pids:
            time.sleep(0.25)
    if pids:
        raise RuntimeError("Legacy rebuild did not exit gracefully")
    print(json.dumps({"legacy_rebuilds_stopped_after_validation": True}), flush=True)

def restart_api(root, expected_count):
    """Restart ONLY this project's port-5050 API, never pkill all uvicorn."""
    import signal
    import urllib.request
    pids = []
    for item in Path("/proc").iterdir():
        if not item.name.isdigit():
            continue
        try:
            if (item / "cwd").resolve() != root.resolve():
                continue
            argv = (item / "cmdline").read_bytes().decode().split("\0")
            if "services.arabic_api:app" in argv and "--port" in argv and argv[argv.index("--port") + 1] == "5050":
                if "--reload" in argv or "--workers" in argv:
                    raise RuntimeError("Use the existing service supervisor to restart a multiprocess API")
                pids.append(int(item.name))
        except (OSError, UnicodeError, IndexError):
            continue
    if len(pids) > 1:
        raise RuntimeError("Multiple project API processes; use the supervisor to restart")
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 30
    while pids and time.monotonic() < deadline:
        pids = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        if pids:
            time.sleep(0.25)
    if pids:
        raise RuntimeError("API did not exit gracefully")
    python = root / "venv/bin/python"
    (root / "logs").mkdir(exist_ok=True)
    with (root / "logs/index-fast-api.log").open("ab") as log:
        subprocess.Popen([str(python), "-m", "uvicorn", "services.arabic_api:app",
                          "--host", os.getenv("ARABIC_HOST", "127.0.0.1"), "--port", "5050"],
                         cwd=root, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:5050/health", timeout=3) as response:
                state = json.load(response)
            if state.get("faiss_ready") and state.get("corpus_size") == expected_count:
                print(json.dumps({"api_health": state}), flush=True)
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("API health did not confirm the new index; see logs/index-fast-api.log")


def install(args):
    root = args.project.resolve()
    if old_build_running(root) and not getattr(args, "replace_legacy", False):
        raise RuntimeError("The old rebuild_index.py is still running; wait or explicitly --replace-legacy")
    corpus = root / "corpus.jsonl"
    rows, signature = load_corpus(corpus)
    with exclusive_lock(root / ".index-fast-install.lock"):
        releases = root / ".index-releases"
        releases.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".incoming-", dir=releases) as temporary:
            staged = Path(temporary)
            unpack_artifact(args.artifact, staged, len(rows) * DIM * 4 + len(rows) * 4096 + 1024 * 1024)
            manifest = inspect_artifact(staged, corpus)
            if args.validate_only:
                print(json.dumps({"validated": True, "count": len(rows), "dimension": DIM}))
                return
            if old_build_running(root):
                if not getattr(args, "replace_legacy", False):
                    raise RuntimeError("A legacy rebuild started during validation")
                stop_legacy_build(root)
            release = releases / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
            shutil.copytree(staged, release)
        if sha256(corpus) != signature or old_build_running(root):
            raise RuntimeError("Corpus/build state changed before installation")
        target = root / "index"
        previous = target.resolve() if target.exists() else None
        backup = None
        link = root / (".index-link-" + uuid.uuid4().hex)
        try:
            link.symlink_to(release, target_is_directory=True)
            if target.exists() and not target.is_symlink():
                backup = root / ("index.backup-" + uuid.uuid4().hex[:12])
                target.rename(backup)
                previous = backup
            try:
                os.replace(link, target)
            except BaseException:
                if backup and not target.exists():
                    backup.rename(target)
                raise
        finally:
            link.unlink(missing_ok=True)
        print(json.dumps({"installed": str(release), "previous_index": str(previous) if previous else None,
                          "count": manifest["count"], "dimension": DIM}), flush=True)
        if args.restart:
            restart_api(root, len(rows))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("build", help="CUDA build, or explicit CPU benchmark")
    cmd.add_argument("--corpus", type=Path, default=ROOT / "corpus.jsonl")
    cmd.add_argument("--output", type=Path, default=ROOT / ".index-fast/output")
    cmd.add_argument("--work-dir", type=Path, default=ROOT / ".index-fast/cache")
    cmd.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cmd.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    cmd.add_argument("--revision", help="HF model revision, ideally the server's cached commit")
    cmd.add_argument("--batch-size", type=int, default=512)
    cmd.add_argument("--chunk-size", type=int, default=8192)
    cmd.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    cmd.add_argument("--limit", type=int, help="Benchmark subset; cannot be installed against a full corpus")
    cmd.add_argument("--bundle", type=Path)
    cmd.add_argument("--scp-to", help="Optional user@reachable-host:/incoming.zip; never disable host-key checks")
    cmd.set_defaults(run=build)
    cmd = commands.add_parser("install", help="Validate, back up and activate a result bundle on the server")
    cmd.add_argument("--artifact", type=Path, required=True)
    cmd.add_argument("--project", type=Path, default=ROOT)
    cmd.add_argument("--validate-only", action="store_true")
    cmd.add_argument("--restart", action="store_true", help="Restart ONLY services.arabic_api:app on port 5050")
    cmd.add_argument("--replace-legacy", action="store_true", help="After full validation, stop the same-project legacy CPU rebuild")
    cmd.set_defaults(run=install)
    return cli


def main():
    args = parser().parse_args()
    for name in ("batch_size", "chunk_size", "threads", "limit"):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    try:
        args.run(args)
    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
