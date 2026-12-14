#!/usr/bin/env python3
"""Resumable Hugging Face downloads for the one-step setup, standard library only.

A model is hundreds of files and up to a few hundred GB, and the connection will
drop. The rules that make a rerun continue instead of starting over:

- every file is written to `<name>.part` and renamed only once its size and
  hash check out, so a name without `.part` is always a whole file;
- a rerun asks for `Range: bytes=<what is there>-` and appends; a server that
  answers 200 instead of 206 restarts that file from zero, never appends a
  second copy;
- the hash is computed while the bytes arrive (the prefix already on disk is
  read once when resuming), so the check costs no second pass over the model;
- completed files reused during a repository download are checked against the
  supplied digest too, unless verification is disabled;
- `.colibri-download.json` in the model folder records the repository, the
  revision and the file list, and says when the folder is complete.

The token, when there is one (HF_TOKEN or the file `hf auth login` writes), is
sent as an unredirected header: the resolve URL redirects to a CDN host, and the
token must not follow it there.

On WSL the Linux side's network can be far slower than Windows' on the same
machine (63 KB/s against 3.3 MB/s, measured). `probe_*` time a short ranged
request on both sides, and `download_file` can hand the transfer to Windows'
own curl.exe, writing into the same folder through its \\\\wsl.localhost path.
"""
import fnmatch
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

MANIFEST = ".colibri-download.json"
CHUNK = 1 << 20
USER_AGENT = "colibri-setup"


class DownloadError(RuntimeError):
    pass


def endpoint():
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def hf_token():
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(name):
            return os.environ[name].strip()
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    try:
        with open(os.path.join(home, "token"), encoding="utf-8") as handle:
            token = handle.read().strip()
            return token or None
    except OSError:
        return None


def _request(url, token=None, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    if token:
        # Unredirected: the token reaches huggingface.co, never the CDN it redirects to.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def file_url(repo, revision, path, base=None):
    return (f"{base or endpoint()}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/"
            f"{urllib.parse.quote(path)}")


def _matches(path, patterns):
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def list_repo_files(repo, revision="main", *, include=(), exclude=(), token=None,
                    base=None, opener=None, timeout=60):
    """Files of a model repository: [{path, size, sha256, git_oid}].

    sha256 is the LFS object id (the content hash) when the file is in LFS;
    git_oid is git's blob id otherwise. Follows the Link pagination the API
    uses for long listings."""
    opener = opener or urllib.request.urlopen
    url = (f"{base or endpoint()}/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}"
           "?recursive=true")
    def origin(value):
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
        if port is None:
            port = {"http": 80, "https": 443}.get(parsed.scheme.lower())
        return parsed.scheme.lower(), (parsed.hostname or "").lower(), port

    listing_origin = origin(url)
    files = []
    seen = 0
    while url:
        try:
            with opener(_request(url, token), timeout=timeout) as response:
                entries = json.loads(response.read().decode("utf-8"))
                link = response.headers.get("Link") or ""
        except urllib.error.HTTPError as error:
            error.close()
            if error.code in (401, 403):
                raise DownloadError(f"{repo}: access denied (HTTP {error.code}). If the model is "
                                    "gated, accept its terms on huggingface.co and set HF_TOKEN.")
            if error.code == 404:
                raise DownloadError(f"{repo}@{revision}: not found on {base or endpoint()}")
            raise DownloadError(f"{repo}: listing failed (HTTP {error.code})")
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise DownloadError(f"{repo}: cannot list files ({error})")
        for entry in entries:
            if entry.get("type") != "file":
                continue
            path = entry.get("path", "")
            if include and not _matches(path, include):
                continue
            if exclude and _matches(path, exclude):
                continue
            lfs = entry.get("lfs") or {}
            files.append({"path": path, "size": int(entry.get("size") or 0),
                          "sha256": lfs.get("oid"),
                          "git_oid": None if lfs else entry.get("oid")})
        seen += 1
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        try:
            next_url = urllib.parse.urljoin(url, match.group(1)) if match else None
            if next_url:
                target = urllib.parse.urlsplit(next_url)
                if (origin(next_url) != listing_origin or target.username is not None
                        or target.password is not None):
                    raise ValueError("origin mismatch")
        except ValueError:
            raise DownloadError(f"{repo}: pagination link changes the listing origin") from None
        url = next_url
        if seen > 1000:
            raise DownloadError(f"{repo}: listing does not end")
    return files


def safe_join(root, relative):
    """root/relative, refusing anything that would land outside root."""
    parts = [p for p in relative.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or re.match(r"^[A-Za-z]:", parts[0]):
        raise DownloadError(f"unsafe path in the repository listing: {relative!r}")
    path = os.path.join(root, *parts)
    resolved_root = os.path.realpath(root)
    for candidate in (path, path + ".part"):
        try:
            contained = os.path.commonpath((resolved_root, os.path.realpath(candidate))) == resolved_root
        except ValueError:
            contained = False
        if not contained:
            raise DownloadError(f"repository path resolves outside the model folder: {relative!r}")
    return path


def _hasher(spec):
    """A running hash for the expected digest: sha256 for LFS files, git's blob
    sha1 for the small files git stores itself."""
    if spec.get("sha256"):
        return hashlib.sha256(), spec["sha256"].lower()
    if spec.get("git_oid"):
        sha1 = hashlib.sha1()
        sha1.update(b"blob %d\0" % spec["size"])
        return sha1, spec["git_oid"].lower()
    return None, None


def _feed_prefix(hasher, path, length):
    with open(path, "rb") as handle:
        remaining = length
        while remaining > 0:
            block = handle.read(min(CHUNK * 8, remaining))
            if not block:
                break
            hasher.update(block)
            remaining -= len(block)


class _PartLock:
    """Only one writer of `dest.part` at a time, across processes (the UI's jobs and the
    CLI download to the same place): two appending to one .part made one oversized,
    interleaved file that each writer's own hash still passed (#3425). An OS lock on
    `dest.part.lock`, released when the process ends however it ends; a second writer
    is refused at once rather than made to wait."""

    def __init__(self, dest):
        self.path = dest + ".part.lock"
        self.handle = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise DownloadError(f"{os.path.basename(self.path[:-len('.part.lock')])}: another download "
                                "is writing it; wait for it to finish") from None
        self.handle = handle
        return self

    def __exit__(self, *exc):
        handle, self.handle = self.handle, None
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            handle.close()
        finally:
            # shortcut: a writer that opened the lock file just before this unlink can still
            # lock the old file while a third locks a new one; three starts within that
            # instant only. Upgrade to a lock file kept for good if that is ever seen.
            try:
                os.remove(self.path)
            except OSError:
                pass
        return False


def download_file(url, dest, spec, **kw):
    """Fetch one file to `dest`, resuming `dest.part`, with no other writer of that
    .part (_PartLock). See _download_file."""
    size = int(spec["size"])
    if (os.path.exists(dest) and os.path.getsize(dest) == size
            and (not kw.get("verify", True) or verify_file(dest, spec))):
        return "present"
    with _PartLock(dest):
        return _download_file(url, dest, spec, **kw)


def _download_file(url, dest, spec, *, token=None, progress=None, opener=None,
                   retries=5, timeout=60, verify=True, backoff=(1, 2, 4, 8, 15), notify=None):
    """Fetch one file to `dest`, resuming `dest.part`. Returns "present" when it
    was already complete, "downloaded" otherwise. `progress(done, total, fresh)`
    is called as bytes land: `done` is the file offset, `fresh` is how many of
    those bytes were received in this call (the prefix already on disk is not).
    `notify(text)` hears each failed attempt before the wait for the next one:
    without it a network that does not answer kept the setup silent for minutes
    (#2970)."""
    opener = opener or urllib.request.urlopen
    size = int(spec["size"])
    if (os.path.exists(dest) and os.path.getsize(dest) == size
            and (not verify or verify_file(dest, spec))):
        return "present"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if size == 0:
        with open(part, "wb"):
            pass
    kept = have
    hasher, expected = _hasher(spec) if verify else (None, None)
    if hasher is not None and have:
        _feed_prefix(hasher, part, have)
    attempt = 0
    while have < size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with opener(_request(url, token, headers), timeout=timeout) as response:
                status = getattr(response, "status", None) or response.getcode()
                if have and status == 206:
                    value = response.headers.get("Content-Range") or ""
                    match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", value)
                    if not match:
                        raise DownloadError("server returned an invalid Content-Range for resume")
                    start, end, total = map(int, match.groups())
                    if start != have or not start <= end < size or total != size:
                        raise DownloadError(f"server returned Content-Range {value!r}; "
                                            f"expected byte {have} of {size}")
                elif have:
                    # 200 to a ranged request: the server sent the whole file.
                    have = 0
                    kept = 0
                    hasher, expected = _hasher(spec) if verify else (None, None)
                with open(part, "ab" if have else "wb") as out:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
                        if hasher is not None:
                            hasher.update(block)
                        have += len(block)
                        if progress:
                            progress(have, size, max(0, have - kept))
                        if have > size:
                            break
            if have < size:
                raise ConnectionError(f"connection closed at {have} of {size} bytes")
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 416 and have >= size:
                break
            if error.code in (401, 403, 404):
                raise DownloadError(f"{url}: HTTP {error.code}")
            if attempt >= retries:
                raise DownloadError(f"{url}: HTTP {error.code} after {attempt + 1} attempts")
            failure = f"HTTP {error.code}"
        except DownloadError:
            raise
        except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as error:
            if attempt >= retries:
                raise DownloadError(f"{os.path.basename(dest)}: {error} (rerun to continue "
                                    f"from {have} of {size} bytes)")
            failure = str(getattr(error, "reason", None) or error)
        else:
            continue
        attempt += 1
        delay = backoff[min(attempt - 1, len(backoff) - 1)]
        if notify:
            notify(f"{os.path.basename(dest)}: {failure}; trying again in {delay} s "
                   f"(attempt {attempt + 1} of {retries + 1})")
        time.sleep(delay)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if hasher is not None:
            hasher, expected = _hasher(spec)
            if have:
                _feed_prefix(hasher, part, have)
    on_disk = os.path.getsize(part) if os.path.exists(part) else -1
    if have != size or on_disk != size:   # the file itself, not only what this call counted (#3425)
        if os.path.exists(part):
            os.remove(part)
        raise DownloadError(f"{os.path.basename(dest)}: got {max(have, on_disk)} bytes, expected {size}; "
                            "the partial file was removed, rerun to fetch it again")
    if hasher is not None and hasher.hexdigest() != expected:
        os.remove(part)
        raise DownloadError(f"{os.path.basename(dest)}: checksum mismatch; the partial file "
                            "was removed, rerun to fetch it again")
    os.replace(part, dest)
    return "downloaded"


def verify_file(path, spec):
    """Size and hash of a file someone else wrote (curl.exe)."""
    if not os.path.exists(path) or os.path.getsize(path) != int(spec["size"]):
        return False
    hasher, expected = _hasher(spec)
    if hasher is None:
        return True
    _feed_prefix(hasher, path, int(spec["size"]))
    return hasher.hexdigest() == expected


# ---------------------------------------------------------------- WSL: Windows' curl.exe


def windows_curl():
    """curl.exe on the Windows side, reachable from WSL through interop."""
    for candidate in (shutil.which("curl.exe"), "/mnt/c/Windows/System32/curl.exe",
                      "/mnt/c/WINDOWS/system32/curl.exe"):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def wsl_windows_path(path):
    try:
        out = subprocess.run(["wslpath", "-w", os.path.abspath(path)], capture_output=True,
                             text=True, errors="replace", timeout=10, stdin=subprocess.DEVNULL).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def probe_throughput(url, *, token=None, max_bytes=4 << 20, max_seconds=8.0, opener=None):
    """Bytes per second for a short ranged GET, or None when it failed."""
    opener = opener or urllib.request.urlopen
    start = time.monotonic()
    got = 0
    try:
        request = _request(url, token, {"Range": f"bytes=0-{max_bytes - 1}"})
        with opener(request, timeout=max_seconds + 5) as response:
            first = time.monotonic()
            while got < max_bytes and time.monotonic() - start < max_seconds:
                block = response.read(64 * 1024)
                if not block:
                    break
                got += len(block)
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError):
        return None
    elapsed = max(time.monotonic() - (first if got else start), 1e-3)
    return got / elapsed if got else None


def parse_curl_speed(text):
    try:
        return float((text or "").strip().split()[-1].replace(",", "."))
    except (ValueError, IndexError):
        return None


def probe_throughput_windows(url, curl, *, token=None, max_bytes=4 << 20, max_seconds=8):
    cmd = [curl, "-s", "-L", "--fail", "-r", f"0-{max_bytes - 1}", "--max-time", str(int(max_seconds)),
           "-o", "NUL", "-w", "%{speed_download}", url]
    if token:
        cmd[1:1] = ["-H", f"Authorization: Bearer {token}"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                                timeout=max_seconds + 20, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    # Exit 28 is the expected bound when a slow ranged sample hits --max-time;
    # other failures (including HTTP errors with --fail) are not throughput.
    if result.returncode not in (0, 28):
        return None
    speed = parse_curl_speed(result.stdout)
    return speed if speed and speed > 0 else None


def download_file_windows(url, dest, spec, curl, **kw):
    """download_file_windows with no other writer of `dest.part` (_PartLock, #3425)."""
    size = int(spec["size"])
    if (os.path.exists(dest) and os.path.getsize(dest) == size
            and (not kw.get("verify", True) or verify_file(dest, spec))):
        return "present"
    with _PartLock(dest):
        return _download_file_windows(url, dest, spec, curl, **kw)


def _download_file_windows(url, dest, spec, curl, *, token=None, progress=None, verify=True):
    """The same contract as download_file, with Windows' curl.exe doing the transfer
    into the same `.part` file (curl's own `-C -` resumes it)."""
    size = int(spec["size"])
    if (os.path.exists(dest) and os.path.getsize(dest) == size
            and (not verify or verify_file(dest, spec))):
        return "present"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    prefix = os.path.getsize(part) if os.path.exists(part) else 0
    if prefix > size:
        os.remove(part)
        prefix = 0
    if size == 0:
        with open(part, "wb"):
            pass

    def report(got):
        if progress:
            progress(got, size, max(0, got - prefix))

    if not (os.path.exists(part) and os.path.getsize(part) == size):
        target = wsl_windows_path(part)
        if not target:
            raise DownloadError("wslpath could not translate the target folder for curl.exe")
        # curl has no read timeout: without a speed floor a transfer that stalls
        # keeps the loop below waiting forever. Under 1 KiB/s for a minute (the
        # Python transport's own read timeout) counts as stalled: --retry tries
        # again, and after the last retry setup says to rerun, which resumes the
        # .part (-C -).
        cmd = [curl, "-L", "--fail", "--retry", "5", "--retry-delay", "3", "-s", "-S",
               "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60",
               "-C", "-", "-o", target, url]
        if token:
            cmd[1:1] = ["-H", f"Authorization: Bearer {token}"]
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as errors, \
                subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors) as process:
            while process.poll() is None:
                time.sleep(1.0)
                if os.path.exists(part):
                    report(os.path.getsize(part))
            errors.seek(0)
            err = errors.read()
        if process.returncode != 0 and not (os.path.exists(part) and os.path.getsize(part) == size):
            raise DownloadError(f"curl.exe failed ({process.returncode}): {err.strip()[:200]} "
                                "(rerun to continue)")
    if os.path.exists(part):
        report(os.path.getsize(part))
    if os.path.getsize(part) != size or (verify and not verify_file(part, spec)):
        os.remove(part)
        raise DownloadError(f"{os.path.basename(dest)}: size or checksum mismatch after curl.exe; "
                            "removed, rerun to fetch it again")
    os.replace(part, dest)
    return "downloaded"


# ---------------------------------------------------------------- the repository


def read_manifest(model_dir):
    try:
        with open(os.path.join(model_dir, MANIFEST), encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_manifest(model_dir, data):
    path = safe_join(model_dir, MANIFEST)
    tmp = safe_join(model_dir, MANIFEST + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)
    os.replace(tmp, path)


def split_dirs(value):
    """The folders a split variable lists (';' or ',' separated, spaces trimmed),
    as the engines' st_init_multi reads them."""
    return [part.strip() for part in re.split(r"[;,]", value or "") if part.strip()]


def engine_state(spec):
    """A file the engine writes as it runs: `.coli_usage` (the experts it routed to,
    which it adds every run to and saves back) and the other `.coli_*` files. A
    repository may ship one as a starting point (GLM-5.2's has a `.coli_usage`), but
    from the first run on the copy on disk is the model's own: it counts at any size,
    and a download keeps it instead of fetching the repository's again (#3211)."""
    return os.path.basename(spec["path"]).startswith(".coli_")


def locate(model_dir, spec, extra_dirs=()):
    """Where the file `spec` describes is, whole: in model_dir at its path, or, for a
    model split across drives, a shard in one of extra_dirs under its own name (the
    engine indexes the .safetensors of every extra folder by file name and reads
    everything else from model_dir only). None when it is in neither. The engine's
    own state (engine_state) is there at any size."""
    size = int(spec["size"])
    path = safe_join(model_dir, spec["path"])
    if os.path.isfile(path) and (os.path.getsize(path) == size or engine_state(spec)):
        return path
    name = os.path.basename(spec["path"])
    if name.endswith(".safetensors"):
        for folder in extra_dirs:
            other = os.path.join(folder, name)
            if os.path.isfile(other) and os.path.getsize(other) == size:
                return other
    return None


def is_complete(model_dir, extra_dirs=()):
    """The folder holds every file the manifest lists, at its size; a shard may
    sit in one of extra_dirs instead (locate)."""
    manifest = read_manifest(model_dir)
    if not manifest or not manifest.get("complete"):
        return False
    return all(locate(model_dir, spec, extra_dirs) for spec in manifest.get("files", []))


def bytes_present(model_dir, files, extra_dirs=()):
    """What is already on disk for these files, whole (in model_dir or, a shard,
    in one of extra_dirs) or partial."""
    total = 0
    for spec in files:
        path = safe_join(model_dir, spec["path"])
        if locate(model_dir, spec, extra_dirs):
            total += int(spec["size"])
        elif os.path.exists(path + ".part"):
            total += min(os.path.getsize(path + ".part"), int(spec["size"]))
    return total


# COLI_HF_XET=1 (#3179): each file through huggingface_hub's own download (Xet where hf_xet is installed: about
# 96 MB/s against 17 to 38 for the built-in one on the report's host), the same size and hash checks after it.
# Off by default: the built-in downloader needs no package and resumes a .part file. A failure, a library that
# does not import or a version known to break downloads goes back to the built-in one, and says so.
XET_BAD_VERSIONS = {"2.5.0"}   # an httpx decoder TypeError on the report's VM (#3179)


def xet_wanted():
    return os.environ.get("COLI_HF_XET", "").strip().lower() in ("1", "yes", "on", "true")


def _say(notify, text):
    if notify:
        notify(text)


def xet_hub(notify=None):
    """huggingface_hub when COLI_HF_XET asks for it and it can be used, else None (each case said)"""
    if not xet_wanted():
        return None
    try:
        import huggingface_hub as hub
    except Exception as error:   # noqa: BLE001 - any import failure means the built-in path
        _say(notify, f"COLI_HF_XET: huggingface_hub does not import ({error}); the built-in downloader")
        return None
    version = getattr(hub, "__version__", "?")
    if version in XET_BAD_VERSIONS:
        _say(notify, f"COLI_HF_XET: huggingface_hub {version} breaks downloads on some hosts (#3179); "
                     "the built-in downloader (install another version to use it)")
        return None
    try:
        import hf_xet  # noqa: F401
        xet = True
    except Exception:   # noqa: BLE001
        xet = False
    _say(notify, f"downloader: huggingface_hub {version}, " + ("Xet" if xet else "no hf_xet installed: its plain HTTP"))
    return hub


def download_file_hub(hub, repo, revision, model_dir, spec, *, token=None, progress=None, verify=True, notify=None):
    """spec's file into model_dir by huggingface_hub (COLI_HF_XET); the rate said for a file of 64 MiB or more"""
    dest = safe_join(model_dir, spec["path"])
    size = int(spec["size"])
    started = time.time()
    got = hub.hf_hub_download(repo_id=repo, filename=spec["path"], revision=revision,
                              local_dir=model_dir, token=token or None)
    if os.path.abspath(got) != os.path.abspath(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(got, dest)
    if os.path.getsize(dest) != size or (verify and not verify_file(dest, spec)):
        raise DownloadError(f"{spec['path']}: huggingface_hub's file does not match the listing's size or hash")
    seconds = max(time.time() - started, 1e-6)
    if size >= (64 << 20):
        _say(notify, f"{spec['path']}: {size / 1e9:.2f} GB in {seconds:.0f} s, {human_rate(size / seconds)} (huggingface_hub)")
    if progress:
        progress(size, size, size)


def download_repo(repo, revision, model_dir, files, *, token=None, progress=None,
                  base=None, opener=None, curl=None, retries=5, verify=True, extra_dirs=(),
                  notify=None):
    """Every listed file into model_dir, small files first (so config.json and the
    tokenizer are there early), then the shards by size. `progress(event)` gets
    dicts with file, file_done, file_total, done, total, and fresh. `done` is the
    bytes of the model already accounted for, including files that were here
    before this call; `fresh` is only what the network delivered this call.
    A shard already whole in one of extra_dirs (a model split across drives) is
    not fetched again."""
    os.makedirs(model_dir, exist_ok=True)
    files = sorted(files, key=lambda spec: (spec["size"] > (64 << 20), spec["size"], spec["path"]))
    manifest = {"repo": repo, "revision": revision, "complete": False,
                "files": [{"path": s["path"], "size": s["size"]} for s in files]}
    _write_manifest(model_dir, manifest)
    total = sum(int(s["size"]) for s in files)
    done_before = 0
    session_before = 0
    hub = None if curl else xet_hub(notify)   # COLI_HF_XET (#3179); Windows' curl.exe stays the WSL transport
    for spec in files:
        dest = safe_join(model_dir, spec["path"])
        size = int(spec["size"])
        part = dest + ".part"
        located = locate(model_dir, spec, extra_dirs)
        if located:
            kept = size
        elif os.path.exists(part):
            kept = min(os.path.getsize(part), size)
        else:
            kept = 0
        reported = {"fresh": None}

        def on_bytes(have, size, fresh=None, _spec=spec, _base=done_before,
                     _session=session_before, _kept=kept, _reported=reported):
            if fresh is None:
                fresh = _reported["fresh"] if _reported["fresh"] is not None else max(0, have - _kept)
            else:
                _reported["fresh"] = fresh
            if progress:
                progress({"file": _spec["path"], "file_done": have, "file_total": size,
                          "done": _base + have, "total": total, "fresh": _session + fresh})

        if located and engine_state(spec):   # the engine's own copy, whatever its size or bytes now
            done_before += size
            on_bytes(size, size, 0)
            continue
        found = located if extra_dirs else None
        if found and found != dest:
            if verify and not verify_file(found, spec):
                raise DownloadError(f"{found}: checksum mismatch for the requested revision; "
                                    "replace the shard on the split drive and rerun")
            done_before += size
            on_bytes(size, size, 0)
            continue
        url = file_url(repo, revision, spec["path"], base)
        if hub is not None and not located:   # a whole file goes the built-in way: checked, not fetched again
            try:
                download_file_hub(hub, repo, revision, model_dir, spec, token=token, progress=on_bytes,
                                  verify=verify, notify=notify)
                session_before += size if reported["fresh"] is None else reported["fresh"]
                done_before += size
                on_bytes(size, size, size)
                continue
            except Exception as error:   # noqa: BLE001 - its errors are many; the built-in path is the answer to all
                _say(notify, f"COLI_HF_XET: {spec['path']} failed through huggingface_hub ({error}); "
                             "the built-in downloader from here on")
                hub = None
                if os.path.exists(dest) and not verify_file(dest, spec):
                    os.remove(dest)   # what it left is not the file: the built-in path starts it again
        if curl:
            download_file_windows(url, dest, spec, curl, token=token, progress=on_bytes, verify=verify)
        else:
            download_file(url, dest, spec, token=token, progress=on_bytes, opener=opener,
                          retries=retries, verify=verify, notify=notify)
        gained = reported["fresh"] if reported["fresh"] is not None else max(0, size - kept)
        session_before += gained
        done_before += size
        on_bytes(size, size, gained)
    manifest["complete"] = True
    manifest["completed"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_manifest(model_dir, manifest)
    return {"files": len(files), "bytes": total}


def human_rate(bytes_per_second):
    if not bytes_per_second:
        return "?"
    if bytes_per_second >= 1e6:
        return f"{bytes_per_second / 1e6:.1f} MB/s"
    return f"{bytes_per_second / 1e3:.0f} KB/s"


if __name__ == "__main__":
    sys.exit("setup_download.py is a module; run `coli setup`")
