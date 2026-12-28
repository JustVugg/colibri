"""coli run/chat --steps for an image model (#3488): 0 is refused by the engine's rule, not
read as "unset" and replaced by the default; no flag still takes the default."""
import importlib.machinery
import importlib.util
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

_loader = importlib.machinery.SourceFileLoader("coli_cli_steps", str(HERE / "coli"))
_spec = importlib.util.spec_from_loader("coli_cli_steps", _loader)
coli = importlib.util.module_from_spec(_spec)
_loader.exec_module(coli)

INFO = {"default_width": 1024, "default_height": 1024, "default_steps": 8}


class StepsFlag(unittest.TestCase):
    def test_zero_is_refused(self):
        with self.assertRaises(SystemExit) as cm:
            coli.image_settings(types.SimpleNamespace(size=None, steps=0, seed=None), INFO)
        self.assertIn("--steps", str(cm.exception.code))

    def test_unset_takes_the_default_and_a_value_stays(self):
        self.assertEqual(coli.image_settings(types.SimpleNamespace(size=None, steps=None, seed=None), INFO)["steps"], 8)
        self.assertEqual(coli.image_settings(types.SimpleNamespace(size=None, steps=4, seed=None), INFO)["steps"], 4)


if __name__ == "__main__":
    unittest.main()
