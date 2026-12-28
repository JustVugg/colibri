#!/usr/bin/env python3
"""The release's signing keys and the index's signature (setup_components.check_signature reads it).

    release_sign.py keygen --out KEYFILE         a new key, kept under a passphrase; its public key printed
    release_sign.py protect KEYFILE              put a key kept in the clear under a passphrase, in place
    release_sign.py public --key KEYFILE         the public key (no passphrase needed)
    release_sign.py sign FILE --key KEYFILE      FILE.sig: "ed25519 <public key hex> <signature base64>"
    release_sign.py release TAG [--key KEYFILE]  check the release on GitHub against its index, sign the index,
                                                 upload the signature, publish the draft (asked, or --publish)

The secret key lives on the maintainer's machine and nowhere else: not in the repository, not in a CI secret. The
release job builds the archives and an unsigned index; nothing installs from that index until `release` has checked
every archive it names against the file GitHub holds (name, size, SHA-256) and signed it here. Whoever gets into
the GitHub account or a CI run can upload files, but cannot sign them.

A key file is one line. Kept under a passphrase (keygen, protect):

    colibri-sign-key 1 scrypt <n> <r> <p> <salt hex> <seed xor scrypt(passphrase, salt) hex> <public key hex>

or the bare seed (64 hex digits), which tests and a throwaway trial feed use. The public key goes into
setup_components.TRUSTED_KEYS; every terminal built after that trusts an index it signed.
"""
import argparse
import base64
import getpass
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, HERE)

import sig_ed25519  # noqa: E402

MAGIC = "colibri-sign-key"
SCRYPT = (1 << 17, 8, 1)   # n, r, p: 128 MiB and about half a second a try
INDEX_NAME = "colibri-components.json"
TERMINALS_NAME = "colibri-terminals.txt"
DEFAULT_REPO = "JustVugg/colibri"
DEFAULT_KEY = os.path.join("~", ".colibri-release", "sign.key")


class SignError(RuntimeError):
    """A stop the maintainer can act on."""


# ---------------------------------------------------------------- the key file


def _stream(passphrase, salt, n, r, p):
    return hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32, maxmem=1 << 28)


def wrap(seed, passphrase, salt=None, params=SCRYPT):
    """The key file's line for `seed` under `passphrase`."""
    salt = salt or os.urandom(16)
    n, r, p = params
    sealed = bytes(a ^ b for a, b in zip(seed, _stream(passphrase, salt, n, r, p)))
    return f"{MAGIC} 1 scrypt {n} {r} {p} {salt.hex()} {sealed.hex()} {sig_ed25519.public_key(seed).hex()}\n"


def parse(text):
    """{"public": hex, "seed": bytes or None, "sealed": (n, r, p, salt, sealed) or None}"""
    parts = (text or "").split()
    if len(parts) == 1:
        try:
            seed = bytes.fromhex(parts[0])
        except ValueError:
            seed = b""
        if len(seed) != 32:
            raise SignError("a key file holds 32 bytes (64 hex digits) or a key under a passphrase")
        return {"public": sig_ed25519.public_key(seed).hex(), "seed": seed, "sealed": None}
    if len(parts) != 9 or parts[0] != MAGIC or parts[1] != "1" or parts[2] != "scrypt":
        raise SignError("not a colibri signing key file")
    try:
        n, r, p = int(parts[3]), int(parts[4]), int(parts[5])
        salt, sealed, public = bytes.fromhex(parts[6]), bytes.fromhex(parts[7]), parts[8].lower()
        whole = len(sealed) == 32 and len(bytes.fromhex(public)) == 32
    except ValueError:
        whole = False
    if not whole:
        raise SignError("the key file is damaged")
    return {"public": public, "seed": None, "sealed": (n, r, p, salt, sealed)}


def _ask(prompt):
    return getpass.getpass(prompt)


def open_key(path, ask=None):
    """The seed in `path`; a key under a passphrase asks for it (ask(prompt) -> str)."""
    with open(path, encoding="ascii") as f:
        info = parse(f.read())
    if info["seed"] is not None:
        return info["seed"]
    n, r, p, salt, sealed = info["sealed"]
    phrase = (ask or _ask)(f"passphrase of {path}: ")
    seed = bytes(a ^ b for a, b in zip(sealed, _stream(phrase, salt, n, r, p)))
    if sig_ed25519.public_key(seed).hex() != info["public"]:
        raise SignError("wrong passphrase")
    return seed


def new_passphrase(ask=None):
    ask = ask or _ask
    first = ask("new passphrase (12 characters or more): ")
    if len(first) < 12:
        raise SignError("a passphrase of 12 characters or more")
    if ask("the same again: ") != first:
        raise SignError("the two passphrases differ")
    return first


def write_new(path, text):
    """`text` into a new file only its owner reads (never over an existing one)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def keygen(out, ask=None, plain=False):
    if os.path.exists(out):
        raise SignError(f"{out} exists: a key is not overwritten")
    seed = os.urandom(32)
    write_new(out, seed.hex() + "\n" if plain else wrap(seed, new_passphrase(ask)))
    return sig_ed25519.public_key(seed).hex()


def protect(path, ask=None):
    """A key kept in the clear, put under a passphrase in place (it must open to the same key first)."""
    with open(path, encoding="ascii") as f:
        info = parse(f.read())
    if info["seed"] is None:
        raise SignError(f"{path} is under a passphrase already")
    phrase = new_passphrase(ask)
    text = wrap(info["seed"], phrase)
    tmp = path + ".sealing"
    if os.path.exists(tmp):
        os.remove(tmp)
    write_new(tmp, text)
    if open_key(tmp, lambda _prompt: phrase) != info["seed"]:
        os.remove(tmp)
        raise SignError("the sealed key does not open to the same key: nothing changed")
    os.replace(tmp, path)
    return info["public"]


def sign_bytes(seed, data):
    signature = base64.b64encode(sig_ed25519.sign(seed, data)).decode("ascii")
    return f"ed25519 {sig_ed25519.public_key(seed).hex()} {signature}\n"


# ---------------------------------------------------------------- the release on GitHub


def gh(args, binary=False):
    """`gh ARGS`' output (bytes when binary, else text)."""
    r = subprocess.run(["gh", *args], capture_output=True, text=not binary)
    if r.returncode != 0:
        err = r.stderr if not binary else r.stderr.decode("utf-8", "replace")
        raise SignError(f"gh {' '.join(args[:3])}: {err.strip() or 'exit ' + str(r.returncode)}")
    return r.stdout


def find_release(repo, tag, run=gh):
    """The release (a draft too) with tag `tag`, as the API gives it."""
    for page in range(1, 11):
        rows = json.loads(run(["api", f"repos/{repo}/releases?per_page=100&page={page}"]))
        for row in rows:
            if row.get("tag_name") == tag:
                return row
        if len(rows) < 100:
            break
    raise SignError(f"no release {tag} in {repo} (the release job makes it, as a draft)")


def plain_name(name):
    return bool(name) and os.path.basename(name) == name and name not in (".", "..") and "\\" not in name and "/" not in name


def check_release(release, raw_index, terminals_text):
    """Every archive the index names is a file of the release with that size and SHA-256 (GitHub's own digest),
    the index is this release's version, and the install scripts' plain list agrees with it. Lines to show."""
    tag = release.get("tag_name") or ""
    assets = {a.get("name"): a for a in release.get("assets") or []}
    try:
        index = json.loads(raw_index.decode("utf-8"))
    except ValueError:
        raise SignError(f"{INDEX_NAME} is not JSON")
    if not isinstance(index, dict) or index.get("schema_version") != 1:
        raise SignError(f"{INDEX_NAME} is not an index of colibri's packages")
    want = tag[1:] if tag.startswith("v") else tag
    if index.get("version") != want:
        raise SignError(f"the index is version {index.get('version')}, the release is {tag}")
    if not index.get("engines"):
        raise SignError("the index names no engine package")
    rows = ([("engine", e) for e in index["engines"]] + [("terminal", t) for t in index.get("terminals") or []]
            + [("installer", i) for i in index.get("installers") or []])
    problems, total = [], 0
    for kind, entry in rows:
        name = entry.get("archive") or ""
        if not plain_name(name) or (kind == "engine" and not plain_name(entry.get("package") or name)):
            problems.append(f"{kind} {name!r}: not a plain file name")
            continue
        asset = assets.get(name)
        if asset is None:
            problems.append(f"{name}: in the index, not in the release")
            continue
        digest = asset.get("digest") or ""
        if not digest.startswith("sha256:"):
            problems.append(f"{name}: GitHub gives no SHA-256 for it yet (try again in a minute)")
        elif digest[len("sha256:"):] != entry.get("sha256"):
            problems.append(f"{name}: the release's file is not the one the index names (SHA-256 differs)")
        if asset.get("size") != entry.get("bytes"):
            problems.append(f"{name}: {asset.get('size')} bytes in the release, {entry.get('bytes')} in the index")
        total += entry.get("bytes") or 0
    listed = sorted(tuple(line.split()) for line in (terminals_text or "").splitlines() if line.strip())
    wanted = sorted((t.get("platform"), t.get("archive"), t.get("sha256")) for t in index.get("terminals") or [])
    if listed != wanted:
        problems.append(f"{TERMINALS_NAME} does not list the index's terminals")
    if problems:
        raise SignError("the release does not match its index:\n  " + "\n  ".join(problems))
    named = {e.get("archive") for _, e in rows} | {INDEX_NAME, INDEX_NAME + ".sig", TERMINALS_NAME}
    others = sorted(n for n in assets if n not in named)
    return [f"  {len(index['engines'])} engine packages, {len(index.get('terminals') or [])} terminal bundles, "
            f"{len(index.get('installers') or [])} installers, "
            f"{total / 1e9:.2f} GB, each one the file GitHub holds",
            f"  index SHA-256 {hashlib.sha256(raw_index).hexdigest()}",
            f"  other files of the release (the signature does not cover them): {', '.join(others) or 'none'}"]


def asset_bytes(repo, asset, run=gh):
    return run(["api", "-H", "Accept: application/octet-stream", f"repos/{repo}/releases/assets/{asset['id']}"], binary=True)


def _confirm(prompt):
    return input(prompt).strip().lower() in ("y", "yes")


def release(tag, key_path, repo=DEFAULT_REPO, publish=False, yes=False, run=gh, ask=None, confirm=None, out=print):
    """Check the release against its index, sign the index, upload the signature, read both back, publish a draft."""
    import setup_components as sc
    confirm = confirm or _confirm
    trusted = [k.lower() for k in sc.TRUSTED_KEYS]
    with open(key_path, encoding="ascii") as f:
        public = parse(f.read())["public"]
    if public not in trusted:
        raise SignError(f"{key_path}'s key ({public[:16]}...) is not in setup_components.TRUSTED_KEYS: "
                        "no terminal would trust what it signs")
    rel = find_release(repo, tag, run)
    assets = {a.get("name"): a for a in rel.get("assets") or []}
    if INDEX_NAME not in assets:
        raise SignError(f"{tag} has no {INDEX_NAME}: the release job has not finished, or failed")
    raw = asset_bytes(repo, assets[INDEX_NAME], run)
    terminals = asset_bytes(repo, assets[TERMINALS_NAME], run).decode("utf-8") if TERMINALS_NAME in assets else ""
    out(f"{repo} {tag} ({'draft' if rel.get('draft') else 'published'})")
    for line in check_release(rel, raw, terminals):
        out(line)
    if not yes and not confirm(f"sign this index with {public[:16]}...? [y/N] "):
        raise SignError("not signed")
    sig = sign_bytes(open_key(key_path, ask), raw)
    sc.check_signature(raw, sig, keys=trusted)
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, INDEX_NAME + ".sig")
        with open(path, "w", encoding="ascii", newline="\n") as f:   # the same bytes from Windows: no CR before the newline
            f.write(sig)
        run(["release", "upload", tag, path, "--clobber", "--repo", repo])
    # what GitHub serves now: the same index, and a signature over it
    rel = find_release(repo, tag, run)
    assets = {a.get("name"): a for a in rel.get("assets") or []}
    if INDEX_NAME + ".sig" not in assets:
        raise SignError("the signature did not reach the release")
    served = asset_bytes(repo, assets[INDEX_NAME], run)
    if served != raw:
        raise SignError("the release's index changed while it was being signed: run release again")
    sc.check_signature(served, asset_bytes(repo, assets[INDEX_NAME + ".sig"], run).decode("ascii"), keys=trusted)
    out(f"  signed: {INDEX_NAME}.sig is on the release and checks against the index GitHub serves")
    if rel.get("draft"):
        if publish or (not yes and confirm(f"publish {tag} now? [y/N] ")):
            run(["release", "edit", tag, "--draft=false", "--repo", repo])
            out(f"  {tag} published")
        else:
            out(f"  {tag} stays a draft: `gh release edit {tag} --draft=false` publishes it")
    return sig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--out", required=True)
    k.add_argument("--plain", action="store_true", help="no passphrase (a throwaway key for a test feed)")
    pr = sub.add_parser("protect")
    pr.add_argument("key")
    p = sub.add_parser("public")
    p.add_argument("--key", required=True)
    s = sub.add_parser("sign")
    s.add_argument("file")
    s.add_argument("--key", required=True)
    r = sub.add_parser("release")
    r.add_argument("tag")
    r.add_argument("--key", default=DEFAULT_KEY, help=f"default {DEFAULT_KEY}")
    r.add_argument("--repo", default=DEFAULT_REPO)
    r.add_argument("--publish", action="store_true", help="publish the draft once it is signed, without asking")
    r.add_argument("--yes", action="store_true", help="no questions but the passphrase; a draft stays a draft "
                                                      "unless --publish")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "keygen":
            print(keygen(a.out, plain=a.plain))
        elif a.cmd == "protect":
            print(f"{a.key}: under a passphrase now (public key {protect(a.key)})")
        elif a.cmd == "public":
            with open(a.key, encoding="ascii") as f:
                print(parse(f.read())["public"])
        elif a.cmd == "sign":
            seed = open_key(a.key)
            with open(a.file, "rb") as f:
                data = f.read()
            with open(a.file + ".sig", "w", encoding="ascii", newline="\n") as f:
                f.write(sign_bytes(seed, data))
            print(f"{a.file}.sig")
        else:
            release(a.tag, os.path.expanduser(a.key), a.repo, a.publish, a.yes)
    except (RuntimeError, OSError) as error:   # SignError, and setup_components' ComponentError
        sys.exit(f"release_sign: {error}")


if __name__ == "__main__":
    main()
