"""COLI_HF_XET=1: the setup's files through huggingface_hub (Xet), checked as the built-in ones (#3179).

huggingface_hub is not a dependency, so a module of the same name stands in for it: its hf_hub_download
copies the repository's file into local_dir as the real one does. The built-in downloader stays the
default, takes over when the library fails, and refuses the version the report found broken.
"""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_download  # noqa: E402
from fake_hub import FakeHub  # noqa: E402
from test_setup_download import REPO, make_repo  # noqa: E402


class XetDownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "src")
        self.dst = os.path.join(self.tmp.name, "dst")
        self.files = make_repo(self.src)
        self.hub = FakeHub({REPO: self.src})
        self.hub.__enter__()
        self.addCleanup(self.hub.__exit__)
        patcher = mock.patch.object(setup_download.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.calls, self.fail_on, self.said = [], None, []

    def fake_module(self, version="1.2.3"):
        mod = types.ModuleType("huggingface_hub")
        mod.__version__ = version

        def hf_hub_download(repo_id, filename, revision, local_dir, token=None):
            self.calls.append((repo_id, filename, revision))
            if filename == self.fail_on:
                raise OSError("a decoder TypeError")
            out = Path(local_dir, *filename.split("/"))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(Path(self.src, *filename.split("/")).read_bytes())
            return str(out)

        mod.hf_hub_download = hf_hub_download
        return mod

    def run_download(self, env, module):
        files = setup_download.list_repo_files(REPO, "main", base=self.hub.base)
        mods = {"huggingface_hub": module} if module is not None else {}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.dict(sys.modules, mods):
            if module is None:
                sys.modules.pop("huggingface_hub", None)
            setup_download.download_repo(REPO, "main", self.dst, files, base=self.hub.base,
                                         notify=self.said.append)
        for name, data in self.files.items():
            self.assertEqual(Path(self.dst, *name.split("/")).read_bytes(), data, name)
        self.assertTrue(setup_download.is_complete(self.dst))

    def cdn_requests(self):
        return [r for r in self.hub.requests if "/cdn/" in r["path"]]

    def test_every_file_through_the_library_when_asked(self):
        # The hub owns its transport. Logging the selected downloader must not initialise native Xet.
        with mock.patch.dict(sys.modules, {"hf_xet": None}), \
             mock.patch("builtins.__import__", wraps=self._real_import) as imports:
            self.run_download({"COLI_HF_XET": "1"}, self.fake_module())
        self.assertNotIn("hf_xet", [call.args[0] for call in imports.call_args_list])
        self.assertEqual(sorted(c[1] for c in self.calls), sorted(self.files))
        self.assertEqual(self.cdn_requests(), [])
        self.assertTrue(any(s.startswith("downloader: huggingface_hub 1.2.3") for s in self.said), self.said)

    def test_the_built_in_downloader_by_default(self):
        with mock.patch.dict(os.environ, {"COLI_HF_XET": ""}):
            self.run_download({}, self.fake_module())
        self.assertEqual(self.calls, [])
        self.assertTrue(self.cdn_requests())

    def test_the_broken_version_is_refused(self):
        self.run_download({"COLI_HF_XET": "1"}, self.fake_module("2.5.0"))
        self.assertEqual(self.calls, [])
        self.assertTrue(any("2.5.0 breaks downloads" in s for s in self.said), self.said)

    def test_a_failure_goes_back_to_the_built_in_downloader(self):
        self.fail_on = "model-00000.safetensors"
        self.run_download({"COLI_HF_XET": "1"}, self.fake_module())
        self.assertIn(self.fail_on, [c[1] for c in self.calls])
        self.assertTrue(any("failed through huggingface_hub" in s for s in self.said), self.said)
        self.assertTrue(self.cdn_requests())

    def test_no_library_means_the_built_in_downloader(self):
        with mock.patch("builtins.__import__", side_effect=self._no_hub):
            self.run_download({"COLI_HF_XET": "1"}, None)
        self.assertTrue(any("does not import" in s for s in self.said), self.said)
        self.assertTrue(self.cdn_requests())

    _real_import = __import__

    def _no_hub(self, name, *a, **k):
        if name == "huggingface_hub":
            raise ImportError("No module named 'huggingface_hub'")
        return self._real_import(name, *a, **k)


if __name__ == "__main__":
    unittest.main()
