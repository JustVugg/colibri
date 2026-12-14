"""Resumable downloads, against a local fake of the Hugging Face hub.

Nothing here touches the network: tests/fake_hub.py serves a repository from a
temporary folder with the hub's listing API, a redirect to a "CDN" path, Range
support and injected faults. The contract under test: a dropped connection
resumes from the bytes on disk (Range, then append), a server that ignores
Range restarts the file instead of appending a second copy, corrupt bytes never
become a file without `.part`, and the token never follows the redirect.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import setup_download  # noqa: E402
from fake_hub import FakeHub  # noqa: E402

REPO = "tester/tiny-model"


def make_repo(root):
    files = {
        "config.json": b'{"model_type": "qwen3_5_moe_text"}',
        "tokenizer.json": b'{"model": {}}' * 10,
        "model-00000.safetensors": os.urandom(300_000),
        "model-00001.safetensors": os.urandom(200_000),
        "sub/extra.bin": os.urandom(5_000),
        "README.md": b"# readme\n",
    }
    for name, data in files.items():
        path = Path(root, *name.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return files


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "src")
        self.dst = os.path.join(self.tmp.name, "dst")
        self.files = make_repo(self.src)
        self.hub = FakeHub({REPO: self.src})
        self.hub.__enter__()
        self.addCleanup(self.hub.__exit__)
        # Retries without the real backoff sleeps.
        patcher = mock.patch.object(setup_download.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def listing(self, **kw):
        return setup_download.list_repo_files(REPO, "main", base=self.hub.base, **kw)

    def spec(self, name):
        return next(f for f in self.listing() if f["path"] == name)

    def url(self, name):
        return setup_download.file_url(REPO, "main", name, self.hub.base)

    def ranges(self, name):
        return [r["headers"].get("Range") for r in self.hub.requests
                if r["path"].endswith("/" + name) and "/cdn/" in r["path"]]

    def test_windows_empty_file_needs_no_transport(self):
        dest = os.path.join(self.dst, "empty.txt")
        spec = {"size": 0, "git_oid": hashlib.sha1(b"blob 0\0").hexdigest()}
        with mock.patch.object(setup_download, "wsl_windows_path", return_value=None) as translate:
            result = setup_download.download_file_windows(
                "https://example.test/empty.txt", dest, spec, "unused-curl")
        self.assertEqual(result, "downloaded")
        self.assertEqual(Path(dest).read_bytes(), b"")
        self.assertFalse(Path(dest + ".part").exists())
        translate.assert_not_called()
        self.assertEqual(setup_download.download_file_windows(
            "unused", dest, spec, "unused-curl"), "present")

    def test_listing_sizes_hashes_and_filters(self):
        files = {f["path"]: f for f in self.listing()}
        self.assertEqual(set(files), set(self.files))
        shard = files["model-00000.safetensors"]
        self.assertEqual(shard["size"], 300_000)
        self.assertEqual(shard["sha256"], hashlib.sha256(self.files["model-00000.safetensors"]).hexdigest())
        self.assertIsNone(files["config.json"]["sha256"])
        self.assertIsNotNone(files["config.json"]["git_oid"])
        kept = {f["path"] for f in self.listing(exclude=("sub/*", "*.md"))}
        self.assertEqual(kept, {"config.json", "tokenizer.json", "model-00000.safetensors",
                                "model-00001.safetensors"})
        only = {f["path"] for f in self.listing(include=("*.safetensors",))}
        self.assertEqual(only, {"model-00000.safetensors", "model-00001.safetensors"})

    def test_listing_follows_pagination(self):
        self.hub.page_size = 2
        self.assertEqual({f["path"] for f in self.listing()}, set(self.files))

    def test_missing_repo_is_a_clear_error(self):
        with self.assertRaises(setup_download.DownloadError) as caught:
            setup_download.list_repo_files("nobody/nothing", base=self.hub.base)
        self.assertIn("not found", str(caught.exception))

    def test_whole_repo_and_manifest(self):
        files = self.listing()
        events = []
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base,
                                     progress=events.append)
        for name, data in self.files.items():
            self.assertEqual(Path(self.dst, *name.split("/")).read_bytes(), data)
        self.assertTrue(setup_download.is_complete(self.dst))
        self.assertEqual(events[-1]["done"], events[-1]["total"])
        self.assertTrue(all(event["fresh"] == event["done"] for event in events))
        self.assertEqual(events[0]["file"], "README.md")        # small files first
        # A rerun fetches nothing.
        before = len(self.hub.requests)
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
        self.assertEqual(len(self.hub.requests), before)

    def test_engine_state_from_the_repository_counts_at_any_size(self):
        # #3211: GLM-5.2's repository ships a .coli_usage, the experts' history the
        # engine adds to every run; the setup said a model it had used was not complete.
        history = os.urandom(900)
        Path(self.src, ".coli_usage").write_bytes(history)
        files = self.listing()
        self.assertIn(".coli_usage", {f["path"] for f in files})
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
        usage = Path(self.dst, ".coli_usage")
        self.assertEqual(usage.read_bytes(), history)
        self.assertTrue(setup_download.is_complete(self.dst))
        total = sum(f["size"] for f in files)
        for own in (history + os.urandom(300), history[:100]):   # after runs: grown, or rewritten smaller
            with self.subTest(size=len(own)):
                usage.write_bytes(own)
                self.assertTrue(setup_download.is_complete(self.dst))
                self.assertEqual(setup_download.bytes_present(self.dst, files), total)
                before = len(self.hub.requests)
                setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
                self.assertEqual(len(self.hub.requests), before)   # nothing fetched, the history kept
                self.assertEqual(usage.read_bytes(), own)
                self.assertTrue(setup_download.is_complete(self.dst))
        usage.unlink()                                            # gone: fetched again
        self.assertFalse(setup_download.is_complete(self.dst))
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
        self.assertEqual(usage.read_bytes(), history)
        # Every other file still needs its size.
        Path(self.dst, "config.json").write_bytes(b"{}")
        self.assertFalse(setup_download.is_complete(self.dst))

    def test_same_length_file_from_previous_revision_is_downloaded_again(self):
        name = "README.md"
        files = self.listing(include=(name,))
        setup_download.download_repo(REPO, "previous", self.dst, files, base=self.hub.base)
        replacement = b"# newer!\n"
        self.assertEqual(len(replacement), len(self.files[name]))
        Path(self.src, name).write_bytes(replacement)
        current = self.listing(include=(name,))
        self.assertNotEqual(current[0]["git_oid"], files[0]["git_oid"])
        setup_download.download_repo(REPO, "current", self.dst, current, base=self.hub.base)
        self.assertEqual(Path(self.dst, name).read_bytes(), replacement)
        self.assertEqual(setup_download.read_manifest(self.dst)["revision"], "current")

    def test_windows_collector_revalidates_existing_file_before_accepting_it(self):
        name = "README.md"
        spec = self.spec(name)
        dest = os.path.join(self.dst, name)
        os.makedirs(self.dst)
        Path(dest).write_bytes(b"x" * spec["size"])
        # A complete verified .part file can be promoted without invoking WSL or
        # curl, exercising this collector's real cache and checksum decisions.
        Path(dest + ".part").write_bytes(self.files[name])
        self.assertEqual(setup_download.download_file_windows(self.url(name), dest, spec,
                                                              "unused-curl"), "downloaded")
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        self.assertFalse(Path(dest + ".part").exists())

    def test_existing_file_skip_verification_and_missing_hash_controls(self):
        name = "README.md"
        spec = self.spec(name)
        dest = os.path.join(self.dst, name)
        os.makedirs(self.dst)
        cached = b"x" * spec["size"]
        Path(dest).write_bytes(cached)
        for collector, extra in ((setup_download.download_file, ()),
                                 (setup_download.download_file_windows, ("unused-curl",))):
            with self.subTest(collector=collector.__name__):
                self.assertEqual(collector(self.url(name), dest, spec, *extra, verify=False),
                                 "present")
                unknown = dict(spec, sha256=None, git_oid=None)
                self.assertEqual(collector(self.url(name), dest, unknown, *extra), "present")
                self.assertEqual(Path(dest).read_bytes(), cached)

    def test_empty_repository_file_is_completed_and_manifest_is_reusable(self):
        Path(self.src, "empty.txt").write_bytes(b"")
        files = self.listing(include=("empty.txt",))
        self.assertEqual(files[0]["git_oid"], hashlib.sha1(b"blob 0\0").hexdigest())
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
        self.assertEqual(Path(self.dst, "empty.txt").read_bytes(), b"")
        self.assertFalse(Path(self.dst, "empty.txt.part").exists())
        self.assertTrue(setup_download.is_complete(self.dst))
        before = len(self.hub.requests)
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
        self.assertEqual(len(self.hub.requests), before)

    def test_interrupted_download_resumes_with_range(self):
        name = "model-00000.safetensors"
        spec = self.spec(name)
        dest = os.path.join(self.dst, name)
        self.hub.cut_after[name] = 120_000
        with self.assertRaises(setup_download.DownloadError) as caught:
            setup_download.download_file(self.url(name), dest, spec, retries=0)
        self.assertIn("rerun to continue", str(caught.exception))
        self.assertFalse(os.path.exists(dest))
        self.assertEqual(os.path.getsize(dest + ".part"), 120_000)
        # The rerun: asks for the rest only, and the file checks out.
        result = setup_download.download_file(self.url(name), dest, spec, retries=0)
        self.assertEqual(result, "downloaded")
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        self.assertEqual(self.ranges(name)[-1], "bytes=120000-")
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_a_second_writer_of_the_same_part_is_refused(self):
        # #3425: two jobs appending to one .part made an oversized file both hashes passed
        name = "model-00000.safetensors"
        dest = os.path.join(self.dst, name)
        with setup_download._PartLock(dest):
            with self.assertRaises(setup_download.DownloadError) as caught:
                setup_download.download_file(self.url(name), dest, self.spec(name), retries=0)
            self.assertIn("another download", str(caught.exception))
        self.assertFalse(os.path.exists(dest))
        self.assertEqual(setup_download.download_file(self.url(name), dest, self.spec(name), retries=0),
                         "downloaded")
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        self.assertFalse(os.path.exists(dest + ".part.lock"))

    def test_a_part_grown_by_someone_else_is_not_renamed(self):
        # the size on disk, not only the bytes this call counted (#3425)
        name = "model-00000.safetensors"
        dest = os.path.join(self.dst, name)
        grown = []

        def progress(done, total, fresh):
            if not grown:
                grown.append(1)
                with open(dest + ".part", "ab") as other:
                    other.write(b"x" * 1000)

        with self.assertRaises(setup_download.DownloadError) as caught:
            setup_download.download_file(self.url(name), dest, self.spec(name), retries=0,
                                         verify=False, progress=progress)
        self.assertIn("expected", str(caught.exception))
        self.assertFalse(os.path.exists(dest))

    def test_dropped_connection_retries_inside_one_call(self):
        name = "model-00001.safetensors"
        self.hub.cut_after[name] = 50_000
        dest = os.path.join(self.dst, name)
        setup_download.download_file(self.url(name), dest, self.spec(name), retries=2)
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        self.assertEqual(self.ranges(name), [None, "bytes=50000-"])

    def test_each_failed_attempt_is_said_before_the_next(self):
        # #2970: a network that does not answer kept coli setup silent for minutes
        name = "model-00001.safetensors"
        self.hub.cut_after[name] = 50_000
        dest = os.path.join(self.dst, name)
        heard = []
        setup_download.download_file(self.url(name), dest, self.spec(name), retries=2,
                                     backoff=(0,), notify=heard.append)
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        self.assertEqual(len(heard), 1, heard)
        for part in (name, "connection closed at 50000", "trying again in 0 s", "attempt 2 of 3"):
            self.assertIn(part, heard[0])

    def test_an_unreachable_host_is_said_on_every_attempt(self):
        name = "config.json"
        dest = os.path.join(self.dst, name)
        heard = []
        opener = mock.Mock(side_effect=setup_download.urllib.error.URLError(
            "Temporary failure in name resolution"))
        with self.assertRaises(setup_download.DownloadError) as caught:
            setup_download.download_file(self.url(name), dest, self.spec(name), retries=2,
                                         backoff=(0,), opener=opener, notify=heard.append)
        self.assertIn("rerun to continue", str(caught.exception))
        self.assertEqual([h.split("(")[-1] for h in heard], ["attempt 2 of 3)", "attempt 3 of 3)"])
        self.assertTrue(all("Temporary failure in name resolution" in h for h in heard), heard)

    def test_server_ignoring_range_restarts_instead_of_appending(self):
        name = "model-00001.safetensors"
        dest = os.path.join(self.dst, name)
        os.makedirs(self.dst, exist_ok=True)
        Path(dest + ".part").write_bytes(self.files[name][:70_000])
        self.hub.ignore_range = True
        seen = []
        setup_download.download_file(self.url(name), dest, self.spec(name), retries=0,
                                     progress=lambda have, size, fresh: seen.append(fresh))
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        # The prefix was discarded, so the whole file counts as received this call.
        self.assertEqual(seen[-1], len(self.files[name]))

    def test_corrupt_partial_is_removed_not_kept(self):
        name = "model-00000.safetensors"
        dest = os.path.join(self.dst, name)
        os.makedirs(self.dst, exist_ok=True)
        Path(dest + ".part").write_bytes(b"\0" * 100_000)       # wrong bytes, right offset
        with self.assertRaises(setup_download.DownloadError) as caught:
            setup_download.download_file(self.url(name), dest, self.spec(name), retries=0)
        self.assertIn("checksum", str(caught.exception))
        self.assertFalse(os.path.exists(dest))
        self.assertFalse(os.path.exists(dest + ".part"))
        # and the rerun after that starts clean and succeeds
        setup_download.download_file(self.url(name), dest, self.spec(name), retries=0)
        self.assertEqual(Path(dest).read_bytes(), self.files[name])

    def test_oversized_partial_starts_over(self):
        name = "config.json"
        dest = os.path.join(self.dst, name)
        os.makedirs(self.dst, exist_ok=True)
        Path(dest + ".part").write_bytes(b"x" * 10_000)
        setup_download.download_file(self.url(name), dest, self.spec(name), retries=0)
        self.assertEqual(Path(dest).read_bytes(), self.files[name])

    def test_token_reaches_the_hub_and_not_the_cdn(self):
        name = "config.json"
        setup_download.download_file(self.url(name), os.path.join(self.dst, name),
                                     self.spec(name), token="hf_secret", retries=0)
        hub_side = [r for r in self.hub.requests if "/resolve/" in r["path"]]
        cdn_side = [r for r in self.hub.requests if "/cdn/" in r["path"]]
        self.assertEqual(hub_side[-1]["headers"].get("Authorization"), "Bearer hf_secret")
        self.assertIsNone(cdn_side[-1]["headers"].get("Authorization"))

    def test_resume_progress_counts_only_bytes_fetched_this_run(self):
        # The partial shard sorts before the larger one that is already whole.
        # fresh must follow the partial, not jump when that later shard is checked.
        readme, partial, whole = "README.md", "model-00001.safetensors", "model-00000.safetensors"
        prefix = 50_000
        os.makedirs(self.dst)
        Path(self.dst, readme).write_bytes(self.files[readme])
        Path(self.dst, whole).write_bytes(self.files[whole])
        Path(self.dst, partial + ".part").write_bytes(self.files[partial][:prefix])
        files = self.listing(include=(readme, partial, whole))
        events = []
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base,
                                     progress=events.append)
        new_bytes = len(self.files[partial]) - prefix
        for event in events:
            if event["file"] == readme:
                self.assertEqual((event["fresh"], event["done"]), (0, len(self.files[readme])))
            elif event["file"] == partial:
                self.assertEqual(event["fresh"], event["file_done"] - prefix)
                self.assertEqual(event["done"], len(self.files[readme]) + event["file_done"])
            else:
                self.assertEqual(event["file"], whole)
                self.assertEqual(event["fresh"], new_bytes)
                self.assertEqual(event["done"], len(self.files[readme]) + len(self.files[partial])
                                 + event["file_done"])
        self.assertEqual(events[-1]["done"], events[-1]["total"])
        self.assertEqual(events[-1]["fresh"], new_bytes)
        self.assertEqual(Path(self.dst, partial).read_bytes(), self.files[partial])

    def test_bytes_present_counts_partials(self):
        files = self.listing()
        os.makedirs(self.dst, exist_ok=True)
        Path(self.dst, "config.json").write_bytes(self.files["config.json"])
        Path(self.dst, "model-00000.safetensors.part").write_bytes(b"x" * 1000)
        self.assertEqual(setup_download.bytes_present(self.dst, files),
                         len(self.files["config.json"]) + 1000)
        self.assertFalse(setup_download.is_complete(self.dst))

    def test_a_model_split_across_drives(self):
        # #2091: shards moved to a second drive (the engine reads them through
        # K3_DIRS / COLI_MODEL_DIRS / MIMO_DIRS) are still the model's: complete,
        # counted, and never fetched again. Only shards count there: the engine
        # reads config, tokenizer and the rest from model_dir alone.
        files = self.listing()
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base)
        other = os.path.join(self.tmp.name, "second drive")
        os.makedirs(other)
        os.replace(os.path.join(self.dst, "model-00001.safetensors"), os.path.join(other, "model-00001.safetensors"))
        self.assertFalse(setup_download.is_complete(self.dst))
        self.assertEqual(setup_download.split_dirs(f" {other} ;, /nowhere "), [other, "/nowhere"])
        self.assertTrue(setup_download.is_complete(self.dst, ["/nowhere", other]))
        self.assertEqual(setup_download.bytes_present(self.dst, files, [other]), sum(map(len, self.files.values())))
        self.assertEqual(setup_download.locate(self.dst, self.spec("model-00001.safetensors"), [other]),
                         os.path.join(other, "model-00001.safetensors"))
        before = len(self.hub.requests)
        setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base, extra_dirs=[other])
        self.assertEqual(len(self.hub.requests), before, "a shard on the second drive was fetched again")
        self.assertFalse(Path(self.dst, "model-00001.safetensors").exists())
        self.assertTrue(setup_download.is_complete(self.dst, [other]))
        # a shard of another size there is not the one listed
        Path(other, "model-00001.safetensors").write_bytes(b"short")
        self.assertFalse(setup_download.is_complete(self.dst, [other]))
        # and metadata moved away is missing: the engine reads it from model_dir only
        Path(other, "model-00001.safetensors").write_bytes(self.files["model-00001.safetensors"])
        os.replace(os.path.join(self.dst, "config.json"), os.path.join(other, "config.json"))
        self.assertFalse(setup_download.is_complete(self.dst, [other]))

    def test_split_shard_checks_requested_digest_before_completing(self):
        name = "model-00001.safetensors"
        previous = self.spec(name)
        other = Path(self.tmp.name, "second drive")
        other.mkdir()
        shard = other / name
        stale = self.files[name]
        shard.write_bytes(stale)
        Path(self.src, name).write_bytes(b"x" * previous["size"])
        spec = self.spec(name)
        self.assertEqual(spec["size"], previous["size"])
        self.assertNotEqual(spec["sha256"], previous["sha256"])
        with self.assertRaises(setup_download.DownloadError) as caught:
            setup_download.download_repo(REPO, "current", self.dst, [spec],
                                         base=self.hub.base, extra_dirs=[str(other)])
        self.assertIn(str(shard), str(caught.exception))
        self.assertIn("checksum", str(caught.exception))
        self.assertFalse(setup_download.read_manifest(self.dst)["complete"])
        self.assertEqual(shard.read_bytes(), stale)
        self.assertFalse(Path(self.dst, name).exists())

    def test_split_shard_disabled_verification_and_absent_digest(self):
        name = "model-00001.safetensors"
        spec = self.spec(name)
        other = Path(self.tmp.name, "second drive")
        other.mkdir()
        shard = other / name
        stale = b"x" * spec["size"]
        shard.write_bytes(stale)
        for verify, listed in ((False, spec), (True, dict(spec, sha256=None, git_oid=None))):
            with self.subTest(verify=verify):
                before = len(self.hub.requests)
                setup_download.download_repo(REPO, "current", self.dst, [listed],
                                             base=self.hub.base, extra_dirs=[str(other)],
                                             verify=verify)
                self.assertTrue(setup_download.read_manifest(self.dst)["complete"])
                self.assertEqual(shard.read_bytes(), stale)
                self.assertEqual(len(self.hub.requests), before)
                self.assertFalse(Path(self.dst, name).exists())

    def test_repository_download_refuses_existing_symlinks_outside_model_dir(self):
        os.makedirs(self.dst)
        for index, (linked_path, name) in enumerate(((Path(self.dst, "sub"), "sub/extra.bin"),
                                  (Path(self.dst, "model-00000.safetensors.part"), "model-00000.safetensors"))):
            with self.subTest(path=name):
                outside = Path(self.tmp.name, f"outside-{index}")
                outside.mkdir()
                target = outside if name.startswith("sub/") else outside / "part.bin"
                if not name.startswith("sub/"):
                    target.write_bytes(b"")
                try:
                    linked_path.symlink_to(target, target_is_directory=name.startswith("sub/"))
                except NotImplementedError as error:
                    self.skipTest(f"symlinks unavailable: {error}")
                except OSError as error:
                    if os.name == "nt" and getattr(error, "winerror", None) == 1314:
                        self.skipTest(f"symlink privilege unavailable: {error}")
                    raise
                with self.assertRaises(setup_download.DownloadError):
                    setup_download.download_repo(REPO, "main", self.dst, [self.spec(name)], base=self.hub.base)
                self.assertFalse((outside / "extra.bin").exists())
                if not name.startswith("sub/"):
                    self.assertEqual(target.read_bytes(), b"")

    def test_repository_manifest_refuses_existing_symlinks_outside_model_dir(self):
        os.makedirs(self.dst)
        for index, name in enumerate((setup_download.MANIFEST, setup_download.MANIFEST + ".tmp")):
            with self.subTest(path=name):
                outside = Path(self.tmp.name, f"outside-manifest-{index}.json")
                outside.write_bytes(b"keep me")
                linked = Path(self.dst, name)
                try:
                    linked.symlink_to(outside)
                except NotImplementedError as error:
                    self.skipTest(f"symlinks unavailable: {error}")
                except OSError as error:
                    if os.name == "nt" and getattr(error, "winerror", None) == 1314:
                        self.skipTest(f"symlink privilege unavailable: {error}")
                    raise
                try:
                    with self.assertRaises(setup_download.DownloadError):
                        setup_download.download_repo(REPO, "main", self.dst, [self.spec("README.md")], base=self.hub.base)
                    self.assertEqual(outside.read_bytes(), b"keep me")
                finally:
                    linked.unlink()

    def test_unsafe_paths_are_refused(self):
        for bad in ("../escape.bin", "a/../../b", "C:/x", ""):
            with self.subTest(path=bad), self.assertRaises(setup_download.DownloadError):
                setup_download.safe_join(self.dst, bad)

    def test_throughput_probe(self):
        rate = setup_download.probe_throughput(self.url("model-00000.safetensors"),
                                               max_bytes=100_000, max_seconds=5)
        self.assertGreater(rate, 0)
        self.assertEqual(self.ranges("model-00000.safetensors")[-1], "bytes=0-99999")

    def test_curl_speed_parsing(self):
        self.assertEqual(setup_download.parse_curl_speed("3456789.000"), 3456789.0)
        self.assertEqual(setup_download.parse_curl_speed("3456789,500"), 3456789.5)
        self.assertIsNone(setup_download.parse_curl_speed(""))

    def test_windows_probe_rejects_http_error_without_discarding_timeout_sample(self):
        with mock.patch.object(setup_download.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 22, "455465587", "HTTP 404")
            self.assertIsNone(setup_download.probe_throughput_windows(
                "https://example.test/missing", "curl.exe"))
            self.assertIn("--fail", run.call_args.args[0])

            # A bounded probe may time out after transferring useful sample bytes.
            run.return_value = subprocess.CompletedProcess([], 28, "3000000", "timeout")
            self.assertEqual(setup_download.probe_throughput_windows(
                "https://example.test/model", "curl.exe"), 3000000.0)

    def test_verify_file(self):
        name = "model-00001.safetensors"
        path = Path(self.dst, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[name])
        self.assertTrue(setup_download.verify_file(str(path), self.spec(name)))
        path.write_bytes(b"\1" * len(self.files[name]))
        self.assertFalse(setup_download.verify_file(str(path), self.spec(name)))

    def stand_in_curl(self):
        """A curl.exe that does what the transport asks of it: fetch the last
        argument into the file after -o. A script with a shebang on POSIX, a
        .cmd around the same script on Windows."""
        script = Path(self.tmp.name, "curl_stand_in.py")
        script.write_text(
            "import os, sys, urllib.request\n"
            "args = sys.argv[1:]\n"
            "if os.environ.get('CURL_ARGV_LOG'):\n"
            "    open(os.environ['CURL_ARGV_LOG'], 'w').write('\\n'.join(args))\n"
            "out = args[args.index('-o') + 1]\n"
            "data = urllib.request.urlopen(args[-1]).read()\n"
            "open(out, 'wb').write(data)\n")
        if os.name == "nt":
            wrapper = Path(self.tmp.name, "curl.cmd")
            wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n')
            return str(wrapper)
        wrapper = Path(self.tmp.name, "curl.exe")
        wrapper.write_text("#!" + sys.executable + "\n" + script.read_text())
        wrapper.chmod(0o755)
        return str(wrapper)

    def test_windows_curl_transport(self):
        """WSL's slow-network path: Windows' curl.exe writes the .part file, then
        the same size and hash checks decide whether it becomes the file."""
        fake_curl = self.stand_in_curl()
        name = "model-00000.safetensors"
        dest = os.path.join(self.dst, name)
        seen = []
        with mock.patch.object(setup_download, "wsl_windows_path", side_effect=lambda p: p):
            result = setup_download.download_file_windows(
                self.url(name), dest, self.spec(name), fake_curl,
                progress=lambda done, total, fresh=0: seen.append((done, total)))
        self.assertEqual(result, "downloaded")
        self.assertEqual(Path(dest).read_bytes(), self.files[name])
        self.assertEqual(seen[-1], (300_000, 300_000))
        # A transfer that ends with the wrong bytes is not kept.
        other = "model-00001.safetensors"
        bad = dict(self.spec(other), sha256="0" * 64)
        with mock.patch.object(setup_download, "wsl_windows_path", side_effect=lambda p: p), \
                self.assertRaises(setup_download.DownloadError):
            setup_download.download_file_windows(self.url(other), os.path.join(self.dst, other),
                                                 bad, fake_curl)
        self.assertFalse(os.path.exists(os.path.join(self.dst, other)))

    def test_windows_curl_transport_bounds_a_stalled_transfer(self):
        """The Python transport gives up on a connection that sends nothing for
        60 s; curl.exe has no read timeout of its own, and the loop waiting on it
        has no deadline. Without a speed floor a transfer that stalls keeps
        coli setup waiting forever instead of failing with "rerun to continue"."""
        fake_curl = self.stand_in_curl()
        argv_log = Path(self.tmp.name, "curl_argv.txt")
        name = "README.md"
        with mock.patch.object(setup_download, "wsl_windows_path", side_effect=lambda p: p), \
                mock.patch.dict(os.environ, {"CURL_ARGV_LOG": str(argv_log)}):
            setup_download.download_file_windows(
                self.url(name), os.path.join(self.dst, name), self.spec(name), fake_curl)
        argv = argv_log.read_text().split("\n")

        def value(flag):
            self.assertIn(flag, argv)
            return int(argv[argv.index(flag) + 1])

        self.assertGreater(value("--connect-timeout"), 0)
        self.assertGreater(value("--speed-limit"), 0)
        # A floor measured over a full minute, as long as the Python transport's
        # read timeout, so a slow but moving link is not cut off.
        self.assertGreaterEqual(value("--speed-time"), 60)
        self.assertEqual(argv[argv.index("-C") + 1], "-")       # still resumes the .part

    def test_token_from_file(self):
        with tempfile.TemporaryDirectory() as hf_home:
            Path(hf_home, "token").write_text("hf_from_file\n")
            env = {k: v for k, v in os.environ.items()
                   if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            env["HF_HOME"] = hf_home
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(setup_download.hf_token(), "hf_from_file")

    def test_resumed_206_requires_a_matching_content_range(self):
        import io
        class Response(io.BytesIO):
            status = 206
            def __init__(self, content_range):
                super().__init__(b"def")
                self.headers = ({"Content-Range": content_range}
                                if content_range is not None else {})
        dest = os.path.join(self.dst, "range.bin")
        os.makedirs(self.dst)
        for header in (None, "invalid", "bytes 3-5/7", "bytes 3-2/6",
                       "bytes 3-6/6", "bytes 2-4/6"):
            with self.subTest(header=header):
                Path(dest + ".part").write_bytes(b"abc")
                with self.assertRaises(setup_download.DownloadError):
                    setup_download.download_file(
                        "https://example.test/file", dest, {"size": 6},
                        opener=lambda *a, **k: Response(header), retries=0)
                self.assertFalse(Path(dest).exists())
                self.assertEqual(Path(dest + ".part").read_bytes(), b"abc")
        Path(dest + ".part").write_bytes(b"abc")
        setup_download.download_file(
            "https://example.test/file", dest, {"size": 6},
            opener=lambda *a, **k: Response("bytes 3-5/6"), retries=0)
        self.assertEqual(Path(dest).read_bytes(), b"abcdef")


    def test_listing_pagination_resolves_relative_links(self):
        import io
        import json
        class Response(io.BytesIO):
            def __init__(self, entries, link=None):
                super().__init__(json.dumps(entries).encode())
                self.headers = {"Link": link} if link else {}
        seen = []
        def opener(request, **kwargs):
            seen.append(request.full_url)
            if len(seen) == 1:
                return Response([], '<?cursor=next>; rel="next"')
            self.assertEqual(request.full_url,
                             "https://example.test/api/models/test/repo/tree/main?cursor=next")
            return Response([{"type": "file", "path": "config.json", "size": 2}])
        files = setup_download.list_repo_files("test/repo", base="https://example.test",
                                               opener=opener)
        self.assertEqual([f["path"] for f in files], ["config.json"])

    def test_listing_pagination_accepts_equivalent_origin_spellings(self):
        import io
        for base, target in (("https://example.test", "https://EXAMPLE.test:443/page"),
                             ("http://example.test", "http://EXAMPLE.test:80/page")):
            with self.subTest(target=target):
                first = io.BytesIO(b"[]")
                first.headers = {"Link": f'<{target}>; rel="next"'}
                last = io.BytesIO(b"[]")
                last.headers = {}
                opener = mock.Mock(side_effect=[first, last])
                self.assertEqual(setup_download.list_repo_files(
                    "test/repo", base=base, opener=opener), [])
                self.assertEqual(opener.call_count, 2)

    def test_listing_pagination_rejects_changed_ports_and_userinfo(self):
        import io
        for target in ("https://example.test:444/page", "https://user@example.test/page",
                       "http://example.test/page", "https://example.test:invalid/page",
                       "https://example.test:0/page", "https://[invalid/page"):
            with self.subTest(target=target):
                first = io.BytesIO(b"[]")
                first.headers = {"Link": f'<{target}>; rel="next"'}
                opener = mock.Mock(return_value=first)
                with self.assertRaisesRegex(setup_download.DownloadError, "origin"):
                    setup_download.list_repo_files("test/repo", base="https://example.test",
                                                   opener=opener, token="test-token")
                self.assertEqual(opener.call_count, 1)

    def test_listing_rejects_cross_origin_pagination_before_sending_token(self):
        import io
        class Response(io.BytesIO):
            headers = {"Link": '<https://other.test/page>; rel="next"'}
            def __init__(self):
                super().__init__(b"[]")
        def response(request, **kwargs):
            self.assertEqual(request.host, "example.test",
                             "pagination must not send credentials to another origin")
            return Response()
        opener = mock.Mock(side_effect=response)
        with self.assertRaisesRegex(setup_download.DownloadError, "origin"):
            setup_download.list_repo_files("test/repo", base="https://example.test",
                                           token="test-token", opener=opener)
        self.assertEqual(opener.call_count, 1)


if __name__ == "__main__":
    unittest.main()
