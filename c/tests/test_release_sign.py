"""tools/release_sign.py: the signing key under a passphrase, and `release`, which signs a release's index only
when every archive it names is the file GitHub holds. GitHub is a fake `gh` here: no network."""
import base64
import hashlib
import json
import os
import sys
import tempfile
import unittest

C_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, C_DIR)
sys.path.insert(0, os.path.join(C_DIR, "tools"))

import release_sign as rs  # noqa: E402
import setup_components as sc  # noqa: E402
import sig_ed25519  # noqa: E402

FAST = (1 << 10, 8, 1)   # scrypt cheap enough for a test (the real files use rs.SCRYPT)
PHRASE = "correct horse battery"


def answers(*values):
    it = iter(values)
    return lambda _prompt: next(it)


class KeyFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.seed = bytes(range(32))

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_sealed_key_opens_with_its_passphrase_only(self):
        p = self.path("k")
        with open(p, "w") as f:
            f.write(rs.wrap(self.seed, PHRASE, params=FAST))
        text = open(p).read()
        self.assertNotIn(self.seed.hex(), text)
        self.assertEqual(rs.parse(text)["public"], sig_ed25519.public_key(self.seed).hex())
        self.assertEqual(rs.open_key(p, answers(PHRASE)), self.seed)
        with self.assertRaises(rs.SignError) as caught:
            rs.open_key(p, answers("not the passphrase"))
        self.assertIn("wrong passphrase", str(caught.exception))

    def test_keygen_keeps_the_key_sealed_and_never_overwrites(self):
        p = self.path("new.key")
        public = rs.keygen(p, ask=answers(PHRASE, PHRASE))
        if os.name != "nt":
            self.assertEqual(os.stat(p).st_mode & 0o777, 0o600)
        self.assertEqual(rs.parse(open(p).read())["public"], public)
        self.assertEqual(sig_ed25519.public_key(rs.open_key(p, answers(PHRASE))).hex(), public)
        with self.assertRaises(rs.SignError):
            rs.keygen(p, ask=answers(PHRASE, PHRASE))
        with self.assertRaises(rs.SignError):
            rs.keygen(self.path("short.key"), ask=answers("short", "short"))
        with self.assertRaises(rs.SignError):
            rs.keygen(self.path("differ.key"), ask=answers(PHRASE, PHRASE + "!"))
        self.assertFalse(os.path.exists(self.path("short.key")) or os.path.exists(self.path("differ.key")))

    def test_protect_seals_a_clear_key_in_place(self):
        p = self.path("clear.key")
        with open(p, "w") as f:
            f.write(self.seed.hex() + "\n")
        public = rs.protect(p, ask=answers(PHRASE, PHRASE))
        self.assertEqual(public, sig_ed25519.public_key(self.seed).hex())
        self.assertNotIn(self.seed.hex(), open(p).read())
        self.assertEqual(rs.open_key(p, answers(PHRASE)), self.seed)
        if os.name != "nt":
            self.assertEqual(os.stat(p).st_mode & 0o777, 0o600)
        self.assertFalse(os.path.exists(p + ".sealing"))
        with self.assertRaises(rs.SignError):
            rs.protect(p, ask=answers(PHRASE, PHRASE))

    def test_damaged_files_are_named(self):
        for text in ("", "zz", "colibri-sign-key 1 scrypt 1 2 3 00 11 22", "ab" * 31):
            with self.assertRaises(rs.SignError):
                rs.parse(text)


class FakeGitHub:
    """The releases API and `gh release upload/edit`, as release_sign calls them."""

    def __init__(self, tag, files, draft=True):
        self.tag, self.draft, self.files, self.calls = tag, draft, dict(files), []
        self.after_upload = None

    def assets(self):
        return [{"id": i, "name": n, "size": len(b), "digest": "sha256:" + hashlib.sha256(b).hexdigest()}
                for i, (n, b) in enumerate(sorted(self.files.items()))]

    def __call__(self, args, binary=False):
        self.calls.append(args)
        if args[0] == "api" and "releases?" in args[-1]:
            return json.dumps([{"tag_name": "v0.0.1", "draft": False, "assets": []},
                               {"tag_name": self.tag, "draft": self.draft, "assets": self.assets()}])
        if args[0] == "api" and "/releases/assets/" in args[-1]:
            ident = int(args[-1].rsplit("/", 1)[1])
            return sorted(self.files.items())[ident][1]
        if args[:2] == ["release", "upload"]:
            with open(args[3], "rb") as f:
                self.files[os.path.basename(args[3])] = f.read()
            if self.after_upload:
                self.after_upload(self)
            return ""
        if args[:2] == ["release", "edit"]:
            self.draft = False
            return ""
        raise AssertionError(f"unexpected gh {args}")


class Release(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.seed = bytes(range(1, 33))
        self.public = sig_ed25519.public_key(self.seed).hex()
        self.key = os.path.join(self.tmp.name, "sign.key")
        with open(self.key, "w") as f:
            f.write(rs.wrap(self.seed, PHRASE, params=FAST))
        self.saved_keys = sc.TRUSTED_KEYS
        sc.TRUSTED_KEYS = (self.public,)
        engine, terminal = b"engine bytes" * 100, b"terminal bytes" * 50
        self.index = {"schema_version": 1, "version": "2.5.0",
                      "engines": [{"archive": "colibri-engine-2.5.0-linux-x86_64-vulkan.tar.gz", "platform": "linux-x86_64",
                                   "sha256": hashlib.sha256(engine).hexdigest(), "bytes": len(engine)}],
                      "terminals": [{"archive": "colibri-terminal-2.5.0-linux-x86_64.tar.gz", "platform": "linux-x86_64",
                                     "sha256": hashlib.sha256(terminal).hexdigest(), "bytes": len(terminal)}]}
        self.files = {"colibri-engine-2.5.0-linux-x86_64-vulkan.tar.gz": engine,
                      "colibri-terminal-2.5.0-linux-x86_64.tar.gz": terminal, "install.sh": b"#!/bin/sh\n"}
        self.publish_index()

    def tearDown(self):
        sc.TRUSTED_KEYS = self.saved_keys
        self.tmp.cleanup()

    def publish_index(self):
        self.files["colibri-components.json"] = json.dumps(self.index, indent=1).encode()
        t = self.index["terminals"]
        self.files["colibri-terminals.txt"] = "".join(f"{x['platform']} {x['archive']} {x['sha256']}\n" for x in t).encode()

    def run_release(self, gh, **kw):
        kw.setdefault("ask", answers(PHRASE))
        kw.setdefault("confirm", lambda _p: True)
        return rs.release("v2.5.0", self.key, repo="o/r", run=gh, out=lambda *_: None, **kw)

    def test_signs_checks_back_and_publishes(self):
        gh = FakeGitHub("v2.5.0", self.files)
        sig = self.run_release(gh)
        served = gh.files["colibri-components.json.sig"].decode()
        self.assertEqual(served, sig)
        self.assertEqual(sc.check_signature(gh.files["colibri-components.json"], served, keys=[self.public]), self.public)
        self.assertFalse(gh.draft)
        parts = served.split()
        self.assertTrue(sig_ed25519.verify(bytes.fromhex(parts[1]), gh.files["colibri-components.json"],
                                           base64.b64decode(parts[2])))

    def test_a_draft_stays_one_unless_asked(self):
        gh = FakeGitHub("v2.5.0", self.files)
        self.run_release(gh, confirm=lambda prompt: not prompt.startswith("publish"))
        self.assertTrue(gh.draft)
        self.assertIn("colibri-components.json.sig", gh.files)

    def refused(self, gh, words, **kw):
        with self.assertRaises(RuntimeError) as caught:
            self.run_release(gh, **kw)
        self.assertIn(words, str(caught.exception))
        self.assertNotIn("colibri-components.json.sig", gh.files)

    def test_a_swapped_archive_is_not_signed(self):
        gh = FakeGitHub("v2.5.0", self.files)
        gh.files["colibri-engine-2.5.0-linux-x86_64-vulkan.tar.gz"] = b"something else" * 85
        self.refused(gh, "SHA-256 differs")

    def test_a_missing_archive_is_not_signed(self):
        gh = FakeGitHub("v2.5.0", self.files)
        del gh.files["colibri-terminal-2.5.0-linux-x86_64.tar.gz"]
        self.refused(gh, "not in the release")

    def test_another_version_s_index_is_not_signed(self):
        self.index["version"] = "2.4.0"
        self.publish_index()
        self.refused(FakeGitHub("v2.5.0", self.files), "version 2.4.0")

    def test_a_path_in_a_name_is_not_signed(self):
        self.index["engines"][0]["archive"] = "../colibri-engine-2.5.0-linux-x86_64-vulkan.tar.gz"
        self.publish_index()
        self.refused(FakeGitHub("v2.5.0", self.files), "not a plain file name")

    def test_the_install_scripts_list_must_agree(self):
        self.files["colibri-terminals.txt"] = b"linux-x86_64 colibri-terminal-2.5.0-linux-x86_64.tar.gz " + b"0" * 64 + b"\n"
        self.refused(FakeGitHub("v2.5.0", self.files), "colibri-terminals.txt")

    def test_a_key_no_terminal_trusts_signs_nothing(self):
        sc.TRUSTED_KEYS = ("22" * 32,)
        gh = FakeGitHub("v2.5.0", self.files)
        self.refused(gh, "not in setup_components.TRUSTED_KEYS")
        self.assertEqual(gh.calls, [])   # stopped before GitHub was asked anything

    def test_wrong_passphrase_signs_nothing(self):
        self.refused(FakeGitHub("v2.5.0", self.files), "wrong passphrase", ask=answers("nope"))

    def test_not_confirmed_signs_nothing(self):
        self.refused(FakeGitHub("v2.5.0", self.files), "not signed", confirm=lambda _p: False)

    def test_an_index_changed_while_signing_is_caught(self):
        gh = FakeGitHub("v2.5.0", self.files)

        def swap(g):
            g.files["colibri-components.json"] = g.files["colibri-components.json"] + b" "
        gh.after_upload = swap
        with self.assertRaises(rs.SignError) as caught:
            self.run_release(gh)
        self.assertIn("changed while it was being signed", str(caught.exception))
        self.assertTrue(gh.draft)

    def test_the_release_s_keys_are_the_trusted_ones(self):
        self.assertEqual(len(self.saved_keys), 2)
        self.assertEqual(len(set(self.saved_keys)), 2)
        for key in self.saved_keys:
            self.assertEqual(len(bytes.fromhex(key)), 32)


if __name__ == "__main__":
    unittest.main()
