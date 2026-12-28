"""Download files of a Hugging Face model repo with the standard library only (no `huggingface_hub`, no `requests`).

`snapshot_download(repo_id, revision, allow_patterns, local_dir)` mirrors the part of the `huggingface_hub` function the package uses:
list the files of the repo, keep those matching `allow_patterns`, download what is missing or has a different size
(resumable, written to `*.part` and renamed when the size and, for large files, the SHA-256 match), return the folder.

Without `local_dir` the files go to `~/.cache/donglaotts/hub/<owner>--<name>/<revision>` (`DONGLAOTTS_HOME` moves the cache).
A token is read from `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` (private repos); `HF_ENDPOINT` changes the server (mirrors).
"""

from __future__ import annotations

import fnmatch
import functools
import hashlib
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_REPO = re.compile(r"^[\w.-]+/[\w.-]+$")


def cache_home() -> Path:
    return Path(os.environ.get("DONGLAOTTS_HOME") or Path.home() / ".cache" / "donglaotts")


def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


@functools.lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext | None:
    """None: Python's default. Windows only: one damaged certificate in the system store makes Python refuse the whole store, before any
    connection (`SSLError: [ASN1: NOT_ENOUGH_DATA]`). Then the certificates are loaded one by one and the damaged ones left out; servers
    are verified as always."""
    try:
        ssl.create_default_context()
        return None
    except ssl.SSLError:
        if sys.platform != "win32":
            raise
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # checks the certificate and the host name
    for store in ("CA", "ROOT"):
        for cert, encoding, trust in ssl.enum_certificates(store):
            if encoding == "x509_asn" and (trust is True or ssl.Purpose.SERVER_AUTH.oid in trust):
                try:
                    context.load_verify_locations(cadata=cert)
                except ssl.SSLError:
                    continue
    context.set_default_verify_paths()  # SSL_CERT_FILE and SSL_CERT_DIR, as in the default context
    return context


class _Redirect(urllib.request.HTTPRedirectHandler):
    """urllib keeps `Authorization` across redirects: drop it when the redirect leaves the host (Hub -> CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        old, to = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if new is not None and (old.scheme, old.netloc) != (to.scheme, to.netloc):
            new.remove_header("Authorization")
        return new


def _open(url: str, headers: dict[str, str] | None = None, retries: int = 4):
    h = {"User-Agent": "donglaotts"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    h.update(headers or {})
    for attempt in range(retries):
        try:
            opener = urllib.request.build_opener(_Redirect, urllib.request.HTTPSHandler(context=_ssl_context()))
            return opener.open(urllib.request.Request(url, headers=h), timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def list_files(repo_id: str, revision: str | None = None) -> list[dict]:
    """[{"path", "size", "sha256" or None}] of every file of the repo at `revision` (default: main)."""
    if not _REPO.match(repo_id):
        raise ValueError(f"{repo_id!r} is not a Hugging Face repo id (expected OWNER/NAME) and is not a local folder")
    rev = urllib.parse.quote(revision or "main", safe="")
    url = f"{_endpoint()}/api/models/{repo_id}/revision/{rev}?blobs=true"
    try:
        with _open(url) as r:
            info = json.load(r)
    except urllib.error.HTTPError as e:
        hint = " (private repo: set HF_TOKEN)" if e.code in (401, 403) else ""
        raise FileNotFoundError(f"cannot read the Hugging Face repo {repo_id!r}: HTTP {e.code}{hint}") from None
    return [
        {"path": f["rfilename"], "size": f.get("size"), "sha256": (f.get("lfs") or {}).get("sha256")}
        for f in info.get("siblings", [])
    ]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(repo_id: str, revision: str | None, f: dict, dest: Path) -> None:
    url = f"{_endpoint()}/{repo_id}/resolve/{urllib.parse.quote(revision or 'main', safe='')}/{urllib.parse.quote(f['path'])}"
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = part.stat().st_size if part.exists() else 0
    if f["size"] and done > f["size"]:
        part.unlink()
        done = 0
    if not (f["size"] and done == f["size"]):
        headers = {"Range": f"bytes={done}-"} if done else {}
        with _open(url, headers) as r:
            if done and r.status != 206:  # the server ignored the range: start over
                done = 0
            total = f["size"] or 0
            t0 = last = time.time()
            with open(part, "ab" if done else "wb") as out:
                while block := r.read(1 << 20):
                    out.write(block)
                    done += len(block)
                    if total > (8 << 20) and sys.stderr.isatty() and time.time() - last > 0.5:
                        last = time.time()
                        rate = done / max(last - t0, 1e-6) / 1e6
                        print(
                            f"\r  {f['path']}: {done / 1e6:.0f}/{total / 1e6:.0f} MB ({rate:.1f} MB/s)",
                            end="",
                            file=sys.stderr,
                        )
            if total > (8 << 20) and sys.stderr.isatty():
                print(file=sys.stderr)
    if f["size"] and part.stat().st_size != f["size"]:
        raise OSError(f"{f['path']}: got {part.stat().st_size} bytes, expected {f['size']} (run again to resume)")
    if f["sha256"] and _sha256(part) != f["sha256"]:
        part.unlink()
        raise OSError(f"{f['path']}: checksum mismatch, the partial file was removed (run again)")
    os.replace(part, dest)


def snapshot_download(
    repo_id: str,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
    local_dir: str | Path | None = None,
) -> str:
    """Download the files of `repo_id` that match `allow_patterns` (all by default); returns the folder holding them."""
    root = Path(local_dir) if local_dir else cache_home() / "hub" / repo_id.replace("/", "--") / (revision or "main")
    root.mkdir(parents=True, exist_ok=True)
    files = [
        f
        for f in list_files(repo_id, revision)
        if not allow_patterns or any(fnmatch.fnmatchcase(f["path"], p) for p in allow_patterns)
    ]
    if not files:
        raise FileNotFoundError(f"no file of {repo_id!r} matches {allow_patterns}")
    for f in files:
        dest = (root / f["path"]).resolve()
        if root.resolve() not in dest.parents:  # never write outside the target folder
            raise ValueError(f"unsafe file name in the repo: {f['path']!r}")
        if dest.is_file() and (f["size"] is None or dest.stat().st_size == f["size"]):
            continue
        _fetch(repo_id, revision, f, dest)
    return str(root)
