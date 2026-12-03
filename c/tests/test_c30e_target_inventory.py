import importlib.util
import pathlib
import sys
import unittest
from unittest.mock import patch

TOOLS = pathlib.Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location("c30e_target_inventory", TOOLS / "c30e_target_inventory.py")
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class FakeGGUF:
    def __init__(self, path):
        self.path = path
        self.tensors = [None] * 120

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def tensor(self, name):
        part = name.split("ffn_")[1].split("_")[0]
        dims = [512, 2048, 256] if part == "down" else [2048, 512, 256]
        if self.path == "bad" and name.startswith("blk.1.") and part == "gate":
            dims = [2048, 511, 256]
        fmt = "IQ3_XXS" if part == "down" else "IQ2_XXS"
        if name.startswith("blk.39.") and part != "down":
            fmt = "IQ2_S"
        return {"dims": dims, "type_name": fmt}


class InventoryTest(unittest.TestCase):
    @patch.object(inventory, "GGUFReader", FakeGGUF)
    def test_static_candidates_do_not_claim_execution(self):
        result = inventory.inventory("ok")
        self.assertEqual(result["candidate_layers"], 39)
        self.assertEqual(result["formats"]["gate"], {"IQ2_S": 1, "IQ2_XXS": 39})
        for key in ("runtime_qualification", "model_identity_verified",
                    "registration_verified", "dispatch_verified"):
            self.assertFalse(result[key])

    @patch.object(inventory, "GGUFReader", FakeGGUF)
    def test_wrong_shape_refused(self):
        with self.assertRaises(ValueError):
            inventory.inventory("bad")


if __name__ == "__main__":
    unittest.main()
